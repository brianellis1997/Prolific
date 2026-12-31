"""Stock clip sourcing node - searches, evaluates, and downloads the best clips."""

import logging
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage

from prolific.core.config import settings
from prolific.shorts.schemas import VisualAsset
from prolific.shorts.services.clip_selector import ClipCandidate, select_best_clip
from prolific.shorts.services.pexels import get_pexels_service
from prolific.shorts.services.pixabay import get_pixabay_service
from prolific.shorts.services.shorts_history import get_shorts_history_service
from prolific.shorts.state import ShortsPipelineState

logger = logging.getLogger(__name__)


class _SubjectOut(__import__("pydantic").BaseModel):
    subject: str = ""


class _SubjectCheck(__import__("pydantic").BaseModel):
    shows_subject: bool


async def extract_animal_subject(topic: str) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    from prolific.services.llm import get_llm_service

    try:
        out = await get_llm_service().invoke_with_structured_output(
            messages=[
                SystemMessage(content=(
                    "Name the one animal this short is about, in 1 to 3 words, for example 'rat', 'sperm whale' "
                    "or 'African jacana'. If the short is not about an animal, return an empty string."
                )),
                HumanMessage(content=f"Topic: {topic}"),
            ],
            output_schema=_SubjectOut, tier="research", temperature=0.0,
        )
        return (out.subject or "").strip()
    except Exception as exc:
        logger.warning(f"Animal subject lookup failed (non-fatal): {exc}")
        return ""


async def thumbnail_shows_subject(url: str, subject: str) -> bool:
    import base64

    from prolific.services.llm import get_llm_service

    data = await _download_thumbnail_bytes(url)
    if not data:
        return False
    try:
        verdict = await get_llm_service().invoke_with_image_structured(
            prompt=(
                f"Is there a {subject} anywhere in this image, at any size? Answer true if that animal is visible, "
                "even small or partly hidden. A close relative that most viewers would call by the same common "
                "name also counts (any penguin for 'Adélie penguin', any rat for 'wood rat'). Answer false if the "
                "image shows only people, other kinds of animals (for example a cat or a mouse when the animal is "
                "a rat), a toy, a drawing or a costume."
            ),
            image_base64=base64.b64encode(data).decode(), output_schema=_SubjectCheck,
            image_format="jpg", tier="vision", temperature=0.0,
        )
        return bool(verdict.shows_subject)
    except Exception as exc:
        logger.warning(f"Subject check failed (non-fatal): {exc}")
        return False


async def pick_verified_candidate(candidates: list[dict], best_idx: int, subject: str, check, limit: int = 4) -> int | None:
    order = [best_idx] + [i for i in range(len(candidates)) if i != best_idx]
    for i in order[:limit]:
        url = candidates[i].get("thumbnail_url")
        if url and await check(url, subject):
            return i
    return None


async def _download_thumbnail_bytes(url: str) -> bytes | None:
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.content
    except Exception:
        return None


async def _search_and_select(
    pexels,
    query: str,
    used_video_ids: set,
    scene_description: str,
    narration_text: str,
    previous_thumbnail: bytes | None,
    opening: bool = False,
) -> tuple[list[dict], int]:
    """Search Pexels, get candidates, use vision to pick the best one.

    Returns (candidates, best_index) where candidates are dicts with video info.
    """
    queries_to_try = [query]
    words = query.split()
    if len(words) > 3:
        queries_to_try.append(" ".join(words[:3]))
    if len(words) > 2:
        queries_to_try.append(" ".join(words[:2]))

    for q in queries_to_try:
        for page in range(1, 3):
            videos = await pexels.search_videos(q, page=page, per_page=8)
            if not videos:
                if page == 1:
                    logger.info(f"No Pexels results for '{q}', trying broader query")
                break

            candidates = pexels.get_candidates(videos, used_video_ids)
            if not candidates:
                logger.info(f"All Pexels page {page} results for '{q}' already used")
                continue

            if len(candidates) == 1:
                return candidates, 0

            clip_candidates = [
                ClipCandidate(
                    video_id=c["video_id"],
                    thumbnail_url=c["thumbnail_url"],
                    preview_urls=c["preview_urls"],
                )
                for c in candidates
            ]

            best_idx = await select_best_clip(
                candidates=clip_candidates,
                scene_description=scene_description,
                narration_text=narration_text,
                previous_clip_thumbnail=previous_thumbnail,
                opening=opening,
            )
            return candidates, best_idx

    return [], 0


def mentions_subject(text: str, subject: str) -> bool:
    import re

    words = re.findall(r"[a-z]+", (subject or "").lower())
    if not words:
        return False
    head = words[-1].rstrip("s") if len(words[-1]) > 3 else words[-1]
    found = {w.rstrip("s") if len(w) > 3 else w for w in re.findall(r"[a-z]+", (text or "").lower())}
    return head in found


async def _cut_from_pool(pool: list[dict], output_path: str, seconds: float, subject: str) -> str:
    from prolific.shorts.services.money_shot import cut_pool_window, pool_windows

    for entry in sorted(pool, key=lambda e: len(e["used"])):
        if len(entry["used"]) >= 3:
            continue
        for start in pool_windows(entry["seconds"], seconds + 0.4, entry["used"])[:2]:
            if await cut_pool_window(entry["path"], output_path, start, seconds + 0.4, subject):
                entry["used"].append((start, seconds + 0.4))
                return entry["creator"]
    return ""


def spoken_words(caption_segments: list, asset: VisualAsset) -> str:
    words = []
    for seg in caption_segments:
        word = seg.word if hasattr(seg, "word") else seg.get("word", "")
        start = seg.start_time if hasattr(seg, "start_time") else seg.get("start_time", 0.0)
        if asset.narration_start - 0.05 <= start < asset.narration_end:
            words.append(word.strip())
    said = " ".join(w for w in words if w)
    return said or asset.script_text or asset.search_query


async def stock_clip_sourcing_node(state: ShortsPipelineState) -> dict:
    """Search, evaluate with vision, and download the best stock clips."""
    logger.info("=== SHORTS: STOCK CLIP SOURCING ===")

    visual_assets = state.get("visual_assets", [])
    stock_segments = [a for a in visual_assets if a.asset_type == "stock_clip"]

    if not stock_segments:
        logger.info("No stock clips to source")
        return {"current_phase": "video_assembly", "messages": [AIMessage(content="No stock clips needed")]}

    pexels = get_pexels_service()
    pixabay = get_pixabay_service()
    history = get_shorts_history_service()
    output_dir = Path(settings.shorts_output_dir) / state["thread_id"] / "clips"
    output_dir.mkdir(parents=True, exist_ok=True)

    previously_used = await history.get_used_clip_ids(source="pexels")
    used_video_ids = set(previously_used)
    logger.info(f"Loaded {len(previously_used)} previously used Pexels clip IDs")

    updated_assets = []
    fallback_to_image = []
    short_id = state.get("thread_id", "")
    topic = state.get("topic", "")
    previous_thumbnail: bytes | None = None
    money_shot_attributions: list[str] = []
    money_shot_credits: dict[int, str] = {}

    # Money-shot pass: pick the 1-2 payoff scenes and source the ACTUAL
    # Creative-Commons footage of the specific event (e.g. an octopus punching
    # a fish), vision-verified, instead of generic stock b-roll. Falls through
    # to the normal Pexels flow for everything else (and for money-shot scenes
    # where no CC clip verifies).
    money_shot_targets: dict[int, tuple[str, str, str, str]] = {}
    if settings.shorts_money_shot_enabled and stock_segments:
        try:
            from prolific.shorts.services.money_shot import identify_money_shots
            scene_texts = [spoken_words(state.get("caption_segments") or [], a) for a in stock_segments]
            picks = await identify_money_shots(
                topic, scene_texts, max_picks=settings.shorts_money_shot_max_per_video,
            )
            for p in picks:
                seg = stock_segments[p.scene_index]
                money_shot_targets[seg.sequence_number] = (
                    p.search_query, p.event_description, p.fallback_query, p.subject,
                )
            if money_shot_targets:
                logger.info(f"Money-shot targets: {[(k, v[0]) for k, v in money_shot_targets.items()]}")
        except Exception as exc:
            logger.warning(f"Money-shot identification failed (non-fatal): {exc}")

    held_shots: dict[int, VisualAsset] = {}
    for k, seg in enumerate(stock_segments[:-1]):
        nxt = stock_segments[k + 1]
        if (
            seg.sequence_number in money_shot_targets
            and nxt.sequence_number == seg.sequence_number + 1
            and nxt.sequence_number not in money_shot_targets
            and seg.duration_seconds + nxt.duration_seconds <= 6.0
        ):
            held_shots[seg.sequence_number] = nxt
    consumed: set[int] = set()
    used_source_urls: set[str] = set()
    used_photos: set[str] = set()
    fair_use_used = 0
    money_shots: dict[int, tuple[str, str]] = {}
    subject_pool: list[dict] = []
    short_subject = next((t[3] for t in money_shot_targets.values() if len(t) > 3 and t[3]), "")
    animal_subject = short_subject or (await extract_animal_subject(topic) if topic else "")
    if animal_subject:
        logger.info(f"Species check on for stock shots that name '{animal_subject}'")

    for asset in stock_segments:
        if asset.sequence_number not in money_shot_targets or asset.sequence_number in consumed:
            continue
        try:
            from prolific.shorts.services.money_shot import find_verified_clip
            ms_query, ms_desc, ms_fallback, ms_subject = money_shot_targets[asset.sequence_number]
            held = held_shots.get(asset.sequence_number)
            ms = await find_verified_clip(
                event_query=ms_query, event_description=ms_desc,
                output_dir=str(output_dir), filename=f"clip_{asset.sequence_number:02d}",
                duration_seconds=asset.duration_seconds + (held.duration_seconds if held else 0.0),
                fallback_query=ms_fallback, subject=ms_subject,
                allow_fair_use=fair_use_used < settings.shorts_money_shot_max_fair_use,
                exclude_urls=used_source_urls, keep_source=True,
            )
            if ms:
                used_source_urls.add(ms.source_url)
                if ms.license_kind == "fair_use":
                    fair_use_used += 1
                if held:
                    asset.duration_seconds = round(asset.duration_seconds + held.duration_seconds, 3)
                    asset.narration_end = held.narration_end
                    consumed.add(held.sequence_number)
                money_shots[asset.sequence_number] = (ms.file_path, f"money_shot_{ms.license_kind}")
                money_shot_credits[asset.sequence_number] = ms.creator
                money_shot_attributions.append(
                    f'\n"{ms.title}" by {ms.creator}, {ms.source_url} ({ms.license})'
                )
                if ms.source_path:
                    subject_pool.append({
                        "path": ms.source_path, "seconds": ms.source_seconds, "creator": ms.creator,
                        "used": [(ms.source_start, ms.source_window)],
                    })
                logger.info(f"[{asset.sequence_number}] MONEY SHOT ({ms_query}): {ms.file_path}")
        except Exception as exc:
            logger.warning(f"[{asset.sequence_number}] Money-shot attempt failed (non-fatal): {exc}")
    if subject_pool:
        logger.info(f"Subject pool for '{short_subject}': {len(subject_pool)} source videos")

    for asset in stock_segments:
        if asset.sequence_number in consumed:
            logger.info(f"[{asset.sequence_number}] Held by the previous real clip")
            continue
        output_path = str(output_dir / f"clip_{asset.sequence_number:02d}.mp4")
        clip_source = "pexels"
        result = None
        video_id = None

        scene_desc = asset.search_query
        narration = asset.script_text or topic

        if asset.sequence_number in money_shots:
            result, clip_source = money_shots[asset.sequence_number]
        elif short_subject and subject_pool and mentions_subject(
            f"{asset.search_query} {spoken_words(state.get('caption_segments') or [], asset)}", short_subject,
        ):
            try:
                pooled = await _cut_from_pool(subject_pool, output_path, asset.duration_seconds, short_subject)
                if pooled:
                    result, clip_source = output_path, "money_shot_pool"
                    money_shot_credits[asset.sequence_number] = pooled
                    logger.info(f"[{asset.sequence_number}] SUBJECT POOL ({short_subject}) from {pooled}")
            except Exception as exc:
                logger.warning(f"[{asset.sequence_number}] Subject pool cut failed (non-fatal): {exc}")

        needs_subject = not result and bool(animal_subject) and mentions_subject(
            f"{asset.search_query} {spoken_words(state.get('caption_segments') or [], asset)}", animal_subject,
        )
        candidates, best_idx = (([], 0) if result else await _search_and_select(
            pexels, asset.search_query, used_video_ids,
            scene_desc, narration, previous_thumbnail, opening=asset.narration_start < 0.1,
        ))
        if candidates and needs_subject:
            verified = await pick_verified_candidate(candidates, best_idx, animal_subject, thumbnail_shows_subject)
            if verified is None:
                logger.info(f"[{asset.sequence_number}] No stock clip shows the {animal_subject}, using a photo instead")
                candidates = []
            else:
                best_idx = verified

        if candidates:
            chosen = candidates[best_idx]
            result, video_id = await pexels.download_and_trim(
                chosen, output_path, asset.duration_seconds,
                asset.width, asset.height, used_video_ids,
            )
            if result and chosen.get("thumbnail_url"):
                previous_thumbnail = await _download_thumbnail_bytes(chosen["thumbnail_url"])

        if not result and topic and not needs_subject:
            topic_words = topic.split()[:3]
            query_words = asset.search_query.split()[:2]
            topic_query = " ".join(topic_words + query_words)
            logger.info(f"[{asset.sequence_number}] Trying topic fallback: '{topic_query}'")
            result, video_id = await pexels.fetch_clip(
                query=topic_query, output_path=output_path,
                duration=asset.duration_seconds, width=asset.width,
                height=asset.height, used_video_ids=used_video_ids, max_pages=1,
            )

        if not result and pixabay and not needs_subject:
            logger.info(f"[{asset.sequence_number}] Trying Pixabay for: '{asset.search_query}'")
            clip_source = "pixabay"
            result, video_id = await pixabay.fetch_clip(
                query=asset.search_query, output_path=output_path,
                duration=asset.duration_seconds, width=asset.width,
                height=asset.height, used_video_ids=used_video_ids,
            )

        if video_id:
            await history.record_clip_usage(
                video_id=video_id, source=clip_source,
                search_query=asset.search_query, short_id=short_id,
            )

        if result:
            updated = VisualAsset(
                id=asset.id,
                sequence_number=asset.sequence_number,
                asset_type="stock_clip",
                search_query=asset.search_query,
                file_path=result,
                width=asset.width,
                height=asset.height,
                duration_seconds=asset.duration_seconds,
                ken_burns_direction=asset.ken_burns_direction,
                narration_start=asset.narration_start,
                narration_end=asset.narration_end,
                script_text=asset.script_text,
                credit=money_shot_credits.get(asset.sequence_number, ""),
            )
            updated_assets.append(updated)
            logger.info(f"[{asset.sequence_number}] Stock clip: {asset.search_query} -> {result}")
        else:
            from prolific.shorts.nodes.image_generation import _search_web_images, fetch_best_photo
            img_dir = output_dir.parent / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            img_path = str(img_dir / f"web_fallback_{asset.sequence_number:02d}.png")

            file_path = None
            try:
                image_query = asset.search_query
                if needs_subject and animal_subject.lower() not in image_query.lower():
                    image_query = f"{animal_subject} {image_query}"
                photo_subject = animal_subject if needs_subject else asset.search_query
                stock_photos: list[str] = []
                try:
                    for photo_query in dict.fromkeys([image_query, photo_subject]):
                        found = await pexels.search_photos(photo_query, per_page=15)
                        stock_photos += [u for u in found if u not in used_photos and u not in stock_photos][:4]
                except Exception as e:
                    logger.warning(f"Pexels photo search failed (non-fatal): {e}")
                photo_url = await fetch_best_photo(stock_photos, img_path, photo_subject, verified_only=True)
                if photo_url:
                    logger.info(f"[{asset.sequence_number}] Pexels photo for '{photo_subject}'")
                else:
                    urls = await _search_web_images(image_query)
                    photo_url = await fetch_best_photo([u for u in urls if u not in used_photos] or urls, img_path, photo_subject)
                if photo_url:
                    used_photos.add(photo_url)
                    file_path = img_path
            except Exception as e:
                logger.warning(f"Web image fallback failed: {e}")

            fallback = VisualAsset(
                id=asset.id,
                sequence_number=asset.sequence_number,
                asset_type="web_image",
                search_query=asset.search_query,
                file_path=file_path,
                width=asset.width,
                height=asset.height,
                duration_seconds=asset.duration_seconds,
                ken_burns_direction=asset.ken_burns_direction,
                script_text=asset.script_text,
            )
            fallback_to_image.append(fallback)
            status = "web image" if file_path else "no fallback"
            logger.warning(f"[{asset.sequence_number}] No stock clip for '{asset.search_query}', fell back to {status}")

    all_updated = updated_assets + fallback_to_image

    for entry in subject_pool:
        Path(entry["path"]).unlink(missing_ok=True)
    pooled_count = sum(len(entry["used"]) - 1 for entry in subject_pool)
    ms_count = len(money_shot_attributions)
    logger.info(
        f"Subject pool shots: {pooled_count}. "
        f"Sourced {len(updated_assets)} stock clips ({ms_count} real-footage money shots), "
        f"{len(fallback_to_image)} fell back to web image"
    )

    out: dict = {
        "visual_assets": all_updated,
        "current_phase": "video_assembly",
        "messages": [AIMessage(content=f"Sourced {len(updated_assets)} clips ({ms_count} money shots, {len(fallback_to_image)} fallbacks)")],
    }
    if money_shot_attributions:
        # Credit the CC sources in the description (CC-BY requirement). The
        # metadata node appends state["attribution_texts"] verbatim.
        out["attribution_texts"] = ["\n\nFootage credits:"] + money_shot_attributions
    return out
