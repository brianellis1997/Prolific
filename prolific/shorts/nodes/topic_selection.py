"""Topic selection node - finds trending content with niche awareness and content mode selection."""

import logging
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from prolific.core.config import settings
from prolific.services.llm import get_llm_service
from prolific.shorts.services.shorts_history import get_shorts_history_service
from prolific.shorts.state import ShortsPipelineState

logger = logging.getLogger(__name__)


class ShortTopicCandidate(BaseModel):
    topic: str
    topic_type: str = "mind_blowing_fact"
    content_mode: str = "news_commentary"
    hook_angle: str = ""
    virality_reason: str = ""
    visual_keywords: list[str] = Field(default_factory=list)
    trending_tie_in: str = ""
    clip_search_queries: list[str] = Field(default_factory=list)
    scene_ideas: list[str] = Field(default_factory=list)
    # Continuation flag: set ONLY when intentionally building on a past short
    # (legitimate "Part 2" with a distinct angle, not a rephrased duplicate).
    is_intentional_continuation: bool = False
    continues_video_id: str | None = None
    distinct_angle: str = ""
    continuation_rationale: str = ""


class ShortTopicBrainstorm(BaseModel):
    candidates: list[ShortTopicCandidate]


class ShortTopicSelection(BaseModel):
    chosen_index: int
    rationale: str


async def _cached_trending_search(search_service, query: str) -> list[dict]:
    import json
    import time
    from pathlib import Path

    path = Path(settings.shorts_trending_cache_path)
    try:
        cache = json.loads(path.read_text()) if path.exists() else {}
    except Exception:
        cache = {}
    entry = cache.get(query)
    if entry and time.time() - entry["at"] < settings.shorts_trending_cache_days * 86400:
        return entry["results"]
    found = await search_service.search(query=query, max_results=5, search_depth="basic")
    results = [{"title": r.title, "snippet": r.snippet[:150], "url": getattr(r, "url", "") or ""} for r in found or []]
    if results:
        cache[query] = {"at": time.time(), "results": results}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache))
        except Exception as e:
            logger.warning(f"Trending cache write failed (non-fatal): {e}")
    return results


async def _get_trending_context(niche: str) -> tuple[str, list[str]]:
    try:
        from prolific.services.web_search import get_web_search_service
        from prolific.shorts.prompts import NICHE_SEARCH_QUERIES
        search_service = get_web_search_service()

        import random
        all_queries = NICHE_SEARCH_QUERIES.get(niche, NICHE_SEARCH_QUERIES["general"])
        queries = random.sample(all_queries, min(5, len(all_queries)))
        logger.info(f"Search queries this run: {queries}")

        all_headlines = []
        all_urls = []
        for query in queries:
            for r in await _cached_trending_search(search_service, query):
                all_headlines.append(f"- {r['title']}: {r['snippet']}")
                if r["url"]:
                    all_urls.append(r["url"])

        seen = set()
        unique = []
        for h in all_headlines:
            key = h[:60]
            if key not in seen:
                seen.add(key)
                unique.append(h)

        logger.info(f"Fetched {len(unique)} trending headlines for niche '{niche}'")
        return "\n".join(unique[:15]), list(dict.fromkeys(all_urls))[:10]

    except Exception as e:
        logger.warning(f"Trending news fetch failed (non-fatal): {e}")
        return "", []


async def _get_past_video_titles() -> list[str]:
    """Fetch recent video titles directly from YouTube — the source of truth."""
    try:
        import asyncio
        import json
        import base64
        import os
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        creds_data = None
        b64 = os.environ.get("SHORTS_CREDENTIALS_B64")
        if b64:
            creds_data = json.loads(base64.b64decode(b64))
        elif Path(settings.shorts_credentials_path).exists():
            creds_data = json.loads(Path(settings.shorts_credentials_path).read_text())

        if not creds_data:
            logger.warning("No shorts credentials for past video lookup")
            return []

        creds = Credentials(
            token=creds_data.get("token"),
            refresh_token=creds_data.get("refresh_token"),
            token_uri=creds_data.get("token_uri"),
            client_id=creds_data.get("client_id"),
            client_secret=creds_data.get("client_secret"),
        )

        def _fetch():
            yt = build("youtube", "v3", credentials=creds)
            resp = yt.search().list(
                part="snippet", forMine=True, type="video",
                maxResults=50, order="date",
            ).execute()
            return [item["snippet"]["title"] for item in resp.get("items", [])]

        titles = await asyncio.get_event_loop().run_in_executor(None, _fetch)
        logger.info(f"Fetched {len(titles)} past video titles from YouTube")
        return titles

    except Exception as e:
        logger.warning(f"YouTube past titles fetch failed (non-fatal): {e}")
        return []


async def _get_shorts_performance_context() -> str:
    """Pull YouTube analytics for the shorts channel to identify top-performing topics."""
    try:
        from prolific.youtube.services.youtube_analytics import YouTubeAnalyticsService
        analytics = YouTubeAnalyticsService(credentials_path=settings.shorts_credentials_path)
        insights = await analytics.get_channel_insights(
            db_path=settings.shorts_history_db_path,
            table="shorts",
        )
        if insights.summary and insights.total_videos_analyzed > 2:
            logger.info(f"Shorts analytics: {insights.total_videos_analyzed} videos analyzed")
            return insights.summary
        return ""
    except Exception as e:
        logger.warning(f"Shorts analytics fetch failed (non-fatal): {e}")
        return ""


async def _verify_clips_available(candidate: ShortTopicCandidate) -> list[str]:
    """Quick check if clips are findable for a candidate. Returns verified URLs."""
    if candidate.content_mode == "news_commentary":
        return []
    if not candidate.clip_search_queries:
        return []

    try:
        from prolific.shorts.services.clip_discovery import discover_clips
        clips = await discover_clips(
            topic=candidate.clip_search_queries[0],
            niche="general",
            max_clips=3,
        )
        return [c["url"] for c in clips if c.get("url")]
    except Exception as e:
        logger.warning(f"Clip verification failed: {e}")
        return []


def _is_ai_video_run() -> bool:
    """Check if this run should use AI video generation (Kling) based on config, time, and day.

    AI video runs on specific hours AND specific days of the week.
    Default: Mon/Wed/Fri at hour 16 (4 PM ET) ONLY.

    Reads env vars directly to avoid stale @lru_cache values.
    """
    import os
    if not settings.kling_enabled or not settings.fal_api_key:
        return False
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("America/New_York"))
        current_hour = now.hour
        current_day = now.weekday()  # 0=Monday, 6=Sunday

        hours_str = os.environ.get("KLING_CRON_HOURS", settings.kling_cron_hours)
        days_str = os.environ.get("KLING_CRON_DAYS", getattr(settings, "kling_cron_days", "0,2,4"))

        allowed_hours = [int(h.strip()) for h in hours_str.split(",") if h.strip()]
        allowed_days = [int(d.strip()) for d in days_str.split(",") if d.strip()]

        result = current_hour in allowed_hours and current_day in allowed_days
        logger.info(
            f"AI video check: hour={current_hour} day={current_day} "
            f"allowed_hours={allowed_hours} allowed_days={allowed_days} -> {result}"
        )
        return result
    except Exception:
        return False


def _format_past_topics_for_prompt(past_records: list, fallback_titles: list[str]) -> str:
    """Format past shorts with video IDs for the brainstorm prompt.

    IDs are required so the LLM can fill `continues_video_id` for intentional
    continuations. Falls back to plain titles for YouTube-search results not in
    our DB.
    """
    lines: list[str] = []
    seen_topics: set[str] = set()
    for record in past_records:
        pub = record.published_at.strftime("%Y-%m-%d") if record.published_at else "?"
        lines.append(f"- [{record.video_id}] {record.topic} (published {pub})")
        seen_topics.add(record.topic.lower().strip())
    for title in fallback_titles:
        if title.lower().strip() in seen_topics:
            continue
        lines.append(f"- {title}")
    return "\n".join(lines) if lines else "(none yet)"


async def _run_dedup_gate(
    candidates: list[ShortTopicCandidate],
    past_records: list,
    normalized_past: set[str],
):
    """Run the prefilter + semantic gate over candidates.

    Returns (accepted_list, rejection_log) for the retry path.
    """
    from prolific.services.topic_dedup import (
        banned_topic_reason,
        check_dedup,
        embed_candidates_batch,
        normalize_title,
        validate_continuation,
    )

    accepted: list[ShortTopicCandidate] = []
    rejection_log: list[tuple[str, object]] = []

    prefilter_keep: list[ShortTopicCandidate] = []
    for c in candidates:
        banned = banned_topic_reason(f"{c.topic} {c.hook_angle}")
        if banned:
            logger.info("TOPIC BANNED short '%s': %s", c.topic[:80], banned)
            stub = type("Stub", (), {"most_similar_topic": f"a banned topic ({banned})", "similarity": 2.0, "top_matches": []})()
            rejection_log.append((c.topic, stub))
            continue
        if normalize_title(c.topic) in normalized_past:
            logger.info("DEDUP PREFILTER REJECTED short '%s' (exact normalized match)", c.topic[:80])
            stub = type("Stub", (), {"most_similar_topic": c.topic, "similarity": 1.0, "top_matches": []})()
            rejection_log.append((c.topic, stub))
        else:
            prefilter_keep.append(c)

    if prefilter_keep and past_records:
        cand_inputs = [(c.topic, c.hook_angle) for c in prefilter_keep]
        cand_embeddings = await embed_candidates_batch(cand_inputs)

        for c, vec in zip(prefilter_keep, cand_embeddings):
            result = check_dedup(c.topic, c.hook_angle, vec, past_records)

            # Validate the continuation flag up-front whenever it's set, even
            # when cosine accepts the candidate. The entity-gate below has a
            # `not c.is_intentional_continuation` bypass — without up-front
            # validation, the LLM can flag any same-day candidate as "Part 2"
            # and dodge BOTH cosine and entity gates. This is exactly how the
            # 2026-05-10 Toxoplasma duplicate slipped through 7 hours after
            # the original. Failing validation demotes the flag so the topic
            # can still ship as fresh, just without bypass privilege.
            if c.is_intentional_continuation and not settings.shorts_allow_continuations:
                logger.info("CONTINUATION FLAG DROPPED short '%s': continuations are off", c.topic[:80])
                c.is_intentional_continuation = False
            if c.is_intentional_continuation:
                is_valid, reason = validate_continuation(
                    continues_video_id=c.continues_video_id,
                    distinct_angle=c.distinct_angle,
                    dedup_result=result,
                    cooldown_days=settings.shorts_continuation_cooldown_days,
                    past_records=past_records,
                )
                if not is_valid:
                    logger.info("CONTINUATION FLAG DEMOTED short '%s': %s", c.topic[:80], reason)
                    c.is_intentional_continuation = False

            if not result.is_dupe:
                accepted.append(c)
                continue

            if c.is_intentional_continuation:
                logger.info("CONTINUATION ACCEPTED short '%s' (parent=%s)", c.topic[:80], c.continues_video_id)
                accepted.append(c)
                continue

            rejection_log.append((c.topic, result))
    else:
        accepted = prefilter_keep

    return accepted, rejection_log


async def topic_selection_node(state: ShortsPipelineState) -> dict:
    """Select a topic with niche awareness and content mode determination.

    Topic selection runs through a semantic dedup gate after brainstorming —
    rejected candidates trigger one retry round with rejection feedback. Only
    candidates flagged as `is_intentional_continuation=True` (with valid parent
    video_id, ≥14-day cooldown for shorts, distinct angle) are allowed to
    bypass the gate.
    """
    from prolific.services.topic_dedup import (
        build_rejection_feedback,
        check_cluster_overlap,
        check_entity_overlap,
        check_opener_variance,
        cluster_extraction,
        entity_extraction,
        hydrate_embeddings,
        normalize_title,
        pick_current_category,
        _composite_text,
        _rich_composite_text,
    )

    logger.info("=== SHORTS: TOPIC SELECTION ===")

    llm_service = get_llm_service()
    history_service = get_shorts_history_service()

    niche = state.get("niche") or settings.shorts_niche or "general"
    logger.info(f"Niche: {niche}")

    if niche == "twitch":
        logger.info("Twitch niche detected — routing directly to twitch_discovery")
        return {
            "niche": niche,
            "content_mode": "twitch_clips",
            "current_phase": "twitch_discovery",
            "messages": [AIMessage(content="Twitch niche: routing to Twitch drama discovery")],
        }

    # Past topics: DB pull (with embeddings) is authoritative, YouTube search is supplementary
    past_records = await history_service.get_past_topics_with_embeddings(
        limit=settings.topic_dedup_max_past_topics,
    )
    if settings.topic_dedup_enabled and past_records:
        async def _persist(vid_id, vec, model_v):
            await history_service.update_embedding(vid_id, vec, model_v)

        async def _persist_entities(vid_id, ents):
            await history_service.update_entities(vid_id, ents)

        async def _persist_clusters(vid_id, clusters):
            await history_service.update_cluster_tags(vid_id, clusters)

        past_records = await hydrate_embeddings(
            records=past_records,
            composite_text_for_record=lambda r: _rich_composite_text(r.topic, r.title, r.script_excerpt),
            persist_callback=_persist,
            persist_entities_callback=_persist_entities,
            persist_clusters_callback=_persist_clusters,
        )

    yt_topics = await _get_past_video_titles()
    past_topics_str = _format_past_topics_for_prompt(past_records, yt_topics)
    past_topics = [r.topic for r in past_records] + yt_topics

    normalized_past: set[str] = {normalize_title(r.topic) for r in past_records}
    normalized_past.update(normalize_title(t) for t in yt_topics)
    normalized_past.discard("")

    trending_context, source_urls = await _get_trending_context(niche)
    scoreboard = ""
    try:
        from prolific.shorts.services.scoreboard import build_scoreboard
        scoreboard = await build_scoreboard()
    except Exception as exc:
        logger.warning(f"Scoreboard failed (non-fatal): {exc}")
    performance_context = scoreboard or await _get_shorts_performance_context()

    # Category cycling — deterministic rotation through content categories so
    # we can't ship a run of all-horror videos again. Position based on total
    # published count, modulo the category list length.
    current_category = None
    if settings.shorts_category_cycling_enabled:
        try:
            total_published = await history_service.count_published()
            current_category = pick_current_category(total_published)
            logger.info(
                f"Category cycling: total_published={total_published} -> "
                f"category={current_category['key']} ({current_category['name']})"
            )
        except Exception as exc:
            logger.warning(f"Category cycling failed (non-fatal): {exc}")
            current_category = None

    # Recent titles for the opener-variance gate. Falls back to the YT-search
    # titles if the DB call fails — they cover roughly the same set anyway.
    recent_titles_for_opener: list[str] = []
    if settings.shorts_opener_variance_enabled:
        try:
            recent_titles_for_opener = await history_service.get_recent_titles(
                limit=settings.shorts_opener_window_size,
            )
        except Exception as exc:
            logger.warning(f"Recent-titles fetch failed for opener gate (non-fatal): {exc}")
            recent_titles_for_opener = yt_topics[: settings.shorts_opener_window_size]

    ai_video_mode = _is_ai_video_run()
    if ai_video_mode:
        logger.info("AI video mode ACTIVE — using scenario-driven topic prompts")

    # Resolve which prompts to use based on niche + AI video mode
    select_prompt: str
    extra_trending = ""

    if niche == "curiosity" and ai_video_mode:
        from prolific.shorts.prompts import (
            SCENARIO_TOPIC_BRAINSTORM_SYSTEM,
            SCENARIO_TOPIC_SELECT_SYSTEM,
            NICHE_SEARCH_QUERIES,
        )
        import random as _random
        scenario_queries = NICHE_SEARCH_QUERIES.get("curiosity_scenario", [])
        if scenario_queries:
            from prolific.services.web_search import get_web_search_service
            search_service = get_web_search_service()
            sampled = _random.sample(scenario_queries, min(3, len(scenario_queries)))
            for q in sampled:
                try:
                    results = await search_service.search(query=q, max_results=3, search_depth="basic")
                    for r in results or []:
                        extra_trending += f"- {r.title}: {r.snippet[:120]}\n"
                except Exception:
                    pass
        brainstorm_template = SCENARIO_TOPIC_BRAINSTORM_SYSTEM
        select_prompt = SCENARIO_TOPIC_SELECT_SYSTEM
        prompt_branch = "scenario"
    elif niche == "curiosity":
        from prolific.shorts.prompts import (
            CURIOSITY_TOPIC_BRAINSTORM_SYSTEM,
            CURIOSITY_TOPIC_SELECT_SYSTEM,
        )
        brainstorm_template = CURIOSITY_TOPIC_BRAINSTORM_SYSTEM
        select_prompt = CURIOSITY_TOPIC_SELECT_SYSTEM
        prompt_branch = "curiosity"
    else:
        from prolific.shorts.prompts import (
            NICHE_DESCRIPTIONS,
            NICHE_TOPIC_BRAINSTORM_SYSTEM,
            TOPIC_SELECT_SYSTEM,
        )
        niche_description = NICHE_DESCRIPTIONS.get(niche, NICHE_DESCRIPTIONS["general"])
        brainstorm_template = NICHE_TOPIC_BRAINSTORM_SYSTEM
        select_prompt = TOPIC_SELECT_SYSTEM
        prompt_branch = "niche"

    combined_trending = (trending_context + "\n" + extra_trending).strip() if trending_context else extra_trending.strip()

    async def _brainstorm(extra_feedback: str = "") -> list[ShortTopicCandidate]:
        prompt_past = past_topics_str
        if extra_feedback:
            prompt_past = past_topics_str + "\n\nREJECTED ON LAST ATTEMPT:\n" + extra_feedback

        if prompt_branch == "scenario":
            prompt = brainstorm_template.format(
                num_candidates=8,
                trending_context=combined_trending if combined_trending else "(no trending data available)",
                past_topics=prompt_past,
                performance_context=performance_context if performance_context else "(no performance data yet — channel is new)",
            )
        elif prompt_branch == "curiosity":
            prompt = brainstorm_template.format(
                num_candidates=8,
                trending_context=trending_context if trending_context else "(no trending data available)",
                past_topics=prompt_past,
                performance_context=performance_context if performance_context else "(no performance data yet — channel is new)",
            )
        else:  # niche
            prompt = brainstorm_template.format(
                niche_description=niche_description,
                num_candidates=8,
                trending_context=trending_context if trending_context else "(no trending data available)",
                past_topics=prompt_past,
            )

        # Inject category-cycling + opener-variance constraints as system-prompt
        # extensions so we don't have to rewrite the niche prompts in-place. These
        # are dynamic per-run signals, not static prompt content.
        if current_category and current_category["key"] != "general":
            prompt += (
                "\n\n═══ CATEGORY ROTATION (HARD CONSTRAINT) ═══\n"
                f"This batch must generate topics in the '{current_category['name']}' category ONLY.\n"
                f"Category description: {current_category['description']}\n"
                "Topics outside this category will be rejected. Pick subjects that genuinely\n"
                "fit — do not force a horror topic into a 'science curiosity' frame, etc."
            )
        if recent_titles_for_opener and settings.shorts_opener_variance_enabled:
            # Show the LLM the recent opener stems so it knows what to avoid up-front
            from prolific.services.topic_dedup import _opener_stem
            opener_counts: dict[str, int] = {}
            for t in recent_titles_for_opener:
                s = _opener_stem(t)
                if s:
                    opener_counts[s] = opener_counts.get(s, 0) + 1
            over_used = sorted(
                ((stem, n) for stem, n in opener_counts.items()
                 if n >= settings.shorts_opener_max_repeats_per_window),
                key=lambda x: -x[1],
            )
            if over_used:
                bullets = "\n".join(f"  - \"{stem}...\" used {n}x recently" for stem, n in over_used)
                prompt += (
                    "\n\n═══ OPENER VARIANCE (HARD CONSTRAINT) ═══\n"
                    "The following title-opening stems have been over-used in the last "
                    f"{settings.shorts_opener_window_size} videos. Your topics MUST NOT "
                    "start with any of them (after stripping articles):\n"
                    f"{bullets}\n"
                    "Use a different leading phrase. Vary cadence and vocabulary."
                )

        result = await llm_service.invoke_with_structured_output(
            messages=[
                SystemMessage(content=prompt),
                HumanMessage(content="Generate topic candidates now."),
            ],
            output_schema=ShortTopicBrainstorm,
            tier="research",
            temperature=0.9,
        )
        return result.candidates

    candidates = await _brainstorm()
    logger.info(f"Brainstormed {len(candidates)} short topic candidates")

    if not candidates:
        return {
            "errors": ["No topic candidates generated"],
            "current_phase": "failed",
        }

    # ---- DEDUP GATE ----
    if settings.topic_dedup_enabled:
        accepted, rejection_log = await _run_dedup_gate(candidates, past_records, normalized_past)

        # Retry once if everything got rejected
        if not accepted and rejection_log:
            feedback_lines = build_rejection_feedback(
                [(t, r) for t, r in rejection_log if hasattr(r, "most_similar_topic")]
            )
            logger.info("DEDUP retry: all %d short candidates rejected, re-brainstorming with feedback", len(rejection_log))
            retry = await _brainstorm(extra_feedback="\n".join(feedback_lines))
            if retry:
                accepted, _ = await _run_dedup_gate(retry, past_records, normalized_past)

        # Hard fallback — never let pipeline stall
        if not accepted:
            logger.warning("DEDUP fallback: picking lowest-similarity short candidate")
            scored = []
            for c, r in rejection_log:
                sim = getattr(r, "similarity", 1.0)
                # Recover the candidate object
                for orig in candidates:
                    if orig.topic == c:
                        scored.append((sim, orig))
                        break
            scored.sort(key=lambda x: x[0])
            accepted = [scored[0][1]] if scored else candidates[:1]
    else:
        accepted = candidates

    if not accepted:
        return {
            "errors": ["All short candidates rejected and fallback failed"],
            "current_phase": "failed",
        }

    # ---- ENTITY GATE (v2) ----
    # Hard-block any candidate whose canonical entities overlap a past short's
    # entities within shorts_continuation_cooldown_days (default 14d). Catches
    # LLM-rephrased entity-rename evasion that the cosine gate misses.
    entity_gate_on = bool(settings.topic_dedup_enabled and settings.topic_dedup_entity_gate_enabled and past_records)

    async def _entity_gate(cands: list[ShortTopicCandidate]) -> tuple[list[ShortTopicCandidate], list[str]]:
        kept: list[ShortTopicCandidate] = []
        notes: list[str] = []
        for c in cands:
            try:
                cand_entities = await entity_extraction(f"{c.topic} | {c.hook_angle}")
            except Exception as exc:
                logger.warning("Entity extraction failed for short '%s': %s — failing open", c.topic[:60], exc)
                kept.append(c)
                continue
            overlap = check_entity_overlap(
                candidate_entities=cand_entities,
                past=past_records,
                cooldown_days=settings.topic_dedup_entity_cooldown_days,
            )
            if overlap.is_dupe and not c.is_intentional_continuation:
                logger.info(
                    "DEDUP entity-gate REJECTED short '%s' — entities=%s, %s",
                    c.topic[:60], cand_entities, overlap.reject_reason,
                )
                notes.append(f"- '{c.topic}' reuses a recent subject: {overlap.reject_reason}")
                continue
            kept.append(c)
        return kept, notes

    # ---- CLUSTER GATE ----
    # Block candidates whose thematic cluster overlaps a recent past video within
    # shorts_cluster_cooldown_days (default 3d). Structural fix for the 5/18
    # Shorts feed throttle event — entity gate let 6 different parasites through
    # in 5 days because each had a distinct entity but they all clustered as
    # "parasites".
    cluster_gate_on = bool(settings.shorts_cluster_gate_enabled and past_records)

    async def _cluster_gate(cands: list[ShortTopicCandidate]) -> tuple[list[ShortTopicCandidate], list[str]]:
        kept: list[ShortTopicCandidate] = []
        notes: list[str] = []
        for c in cands:
            try:
                cand_clusters = await cluster_extraction(f"{c.topic} | {c.hook_angle}")
            except Exception as exc:
                logger.warning("Cluster extraction failed for short '%s': %s — failing open", c.topic[:60], exc)
                kept.append(c)
                continue
            overlap = check_cluster_overlap(
                candidate_clusters=cand_clusters,
                past=past_records,
                cooldown_days=settings.shorts_cluster_cooldown_days,
            )
            if overlap.is_dupe and not c.is_intentional_continuation:
                logger.info(
                    "DEDUP cluster-gate REJECTED short '%s' — clusters=%s, %s",
                    c.topic[:60], cand_clusters, overlap.reject_reason,
                )
                notes.append(f"- '{c.topic}' repeats a recent theme: {overlap.reject_reason}")
                continue
            kept.append(c)
        return kept, notes

    async def _post_gates(cands: list[ShortTopicCandidate]) -> tuple[list[ShortTopicCandidate], list[str], bool]:
        notes: list[str] = []
        stalled = False
        if entity_gate_on:
            kept, entity_notes = await _entity_gate(cands)
            notes += entity_notes
            if kept:
                cands = kept
            else:
                stalled = True
                logger.warning("Entity gate rejected ALL short candidates — keeping cosine-accepted set to avoid stall")
        if cluster_gate_on:
            kept, cluster_notes = await _cluster_gate(cands)
            notes += cluster_notes
            if kept:
                cands = kept
            else:
                stalled = True
                logger.warning("Cluster gate rejected ALL short candidates — keeping entity-accepted set to avoid stall")
        return cands, notes, stalled

    accepted, gate_notes, gates_stalled = await _post_gates(accepted)
    if gates_stalled and gate_notes:
        logger.info("GATE retry: every candidate reused a recent subject or theme, re-brainstorming with feedback")
        retry_candidates = await _brainstorm(extra_feedback="\n".join(gate_notes[:12]))
        if retry_candidates and settings.topic_dedup_enabled:
            retry_accepted, _ = await _run_dedup_gate(retry_candidates, past_records, normalized_past)
        else:
            retry_accepted = retry_candidates
        if retry_accepted:
            retry_kept, _, retry_stalled = await _post_gates(retry_accepted)
            if not retry_stalled:
                accepted = retry_kept
                candidates = candidates + retry_candidates
                logger.info(f"GATE retry succeeded: {len(accepted)} fresh candidates")
            else:
                logger.warning("GATE retry still stalled, keeping the first fallback set")

    # ---- OPENER VARIANCE GATE ----
    # Reject candidates whose 2-word leading stem (article-stripped) already
    # appears too many times in the recent past. Stops "The Terrifying X / The
    # Horrifying Y / The Nightmare Z" cadence fatigue.
    if settings.shorts_opener_variance_enabled and recent_titles_for_opener:
        opener_filtered: list[ShortTopicCandidate] = []
        for c in accepted:
            is_dupe, reason = check_opener_variance(
                candidate_title=c.topic,
                recent_titles=recent_titles_for_opener,
                window=settings.shorts_opener_window_size,
                max_repeats=settings.shorts_opener_max_repeats_per_window,
            )
            if is_dupe:
                logger.info(
                    "DEDUP opener-gate REJECTED short '%s' — %s",
                    c.topic[:60], reason,
                )
                continue
            opener_filtered.append(c)

        if opener_filtered:
            accepted = opener_filtered
        else:
            logger.warning("Opener-variance gate rejected ALL short candidates — keeping cluster-accepted set to avoid stall")

    candidates_str = "\n".join(
        f"[{i}] {c.topic} ({c.topic_type}, mode={c.content_mode}) - {c.hook_angle}"
        + (f" [TRENDING: {c.trending_tie_in}]" if c.trending_tie_in else "")
        + (f" [PART 2 of {c.continues_video_id}: {c.distinct_angle}]" if c.is_intentional_continuation else "")
        for i, c in enumerate(accepted)
    )

    selection_result = await llm_service.invoke_with_structured_output(
        messages=[
            SystemMessage(content=select_prompt),
            HumanMessage(content=(
                f"Candidates:\n{candidates_str}\n\n"
                + (f"{scoreboard}\n\nPrefer the candidate most like WHAT IS WORKING and least like WHAT IS DEAD.\n\n" if scoreboard else "")
                + "Select the best one."
            )),
        ],
        output_schema=ShortTopicSelection,
        tier="research",
        temperature=0.3,
    )

    chosen_idx = max(0, min(selection_result.chosen_index, len(accepted) - 1))
    chosen = accepted[chosen_idx]

    content_mode = chosen.content_mode
    valid_modes = {"news_commentary", "clip_reaction", "clip_compilation", "niche_drama"}
    if content_mode not in valid_modes:
        content_mode = "news_commentary"
    if niche == "curiosity":
        content_mode = "news_commentary"

    verified_urls = []
    if content_mode != "news_commentary":
        verified_urls = await _verify_clips_available(chosen)
        if not verified_urls:
            logger.info(f"No clips found for '{chosen.topic}', falling back to news_commentary")
            content_mode = "news_commentary"
        else:
            logger.info(f"Verified {len(verified_urls)} clips available for '{chosen.topic}'")

    all_urls = list(dict.fromkeys(source_urls + verified_urls))

    logger.info(f"Selected short topic: {chosen.topic}")
    logger.info(f"Type: {chosen.topic_type}")
    logger.info(f"Content mode: {content_mode}")
    logger.info(f"Hook: {chosen.hook_angle}")
    if chosen.scene_ideas:
        logger.info(f"Scene ideas: {len(chosen.scene_ideas)} scenes planned")
        for i, scene in enumerate(chosen.scene_ideas, 1):
            logger.info(f"  Scene {i}: {scene[:80]}")

    category_label = (current_category or {}).get("key", "general")
    selection_rationale = (
        f"Topic: {chosen.topic}\n"
        f"Hook: {chosen.hook_angle}\n"
        f"LLM rationale: {selection_result.rationale}\n"
        f"Virality reason: {chosen.virality_reason}\n"
        f"Performance context used: {bool(performance_context)}\n"
        f"AI video mode: {ai_video_mode}\n"
        f"Category cycle: {category_label}\n"
        f"Candidates considered: {[c.topic for c in candidates]}"
    )
    logger.info(f"Selection rationale: {selection_result.rationale}")
    logger.info(f"Category cycle: {category_label}")

    return {
        "topic": chosen.topic,
        "topic_type": chosen.topic_type,
        "content_mode": content_mode,
        "niche": niche,
        "source_urls": all_urls,
        "past_short_topics": past_topics,
        "scene_ideas": chosen.scene_ideas or [],
        "selection_rationale": selection_rationale,
        "is_intentional_continuation": chosen.is_intentional_continuation,
        "continues_video_id": chosen.continues_video_id,
        "current_phase": "script_writing",
        "messages": [AIMessage(
            content=f"Selected: {chosen.topic} | Mode: {content_mode} | Hook: {chosen.hook_angle}"
        )],
    }
