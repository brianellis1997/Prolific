from collections import Counter
from datetime import datetime, timedelta, timezone
from math import gcd

from prolific.core.config import settings
from prolific.services.topic_dedup import (
    PastTopicEmbedding,
    _SHORTS_CATEGORY_ROTATION,
    check_cluster_overlap,
    pick_current_category,
)
from prolific.shorts.nodes.clip_director import ClipShot, pace_shots
from prolific.shorts.nodes.script_writing import clean_on_screen_hook, hook_problem
from prolific.shorts.nodes.video_assembly import planned_clip_seconds
from prolific.shorts.schemas import CaptionSegment
from prolific.shorts.scheduler import _parse_schedule_hours
from prolific.shorts.services.caption import CaptionService, hook_display_end


def test_rotation_weights_and_slot_independence():
    counts = Counter(_SHORTS_CATEGORY_ROTATION)
    assert counts == {"animal_behavior": 3, "food_secret": 3, "history_detail": 1}
    assert gcd(len(_SHORTS_CATEGORY_ROTATION), len(_parse_schedule_hours())) == 1
    assert pick_current_category(0)["key"] == "animal_behavior"
    assert pick_current_category(7)["key"] == pick_current_category(0)["key"]


def test_failed_run_retries_once_when_nothing_was_published(monkeypatch):
    import asyncio
    import sys
    import types

    from prolific.shorts import scheduler

    added = []

    class FakeScheduler:
        def add_job(self, func, **kwargs):
            added.append(kwargs)

    async def boom():
        raise RuntimeError("Error code: 502 - Provider returned error")

    counts = iter([740, 740])

    async def fake_count():
        return next(counts)

    monkeypatch.setitem(sys.modules, "prolific.shorts.graph", types.SimpleNamespace(run_shorts_pipeline=boom))
    monkeypatch.setattr(scheduler, "_scheduler", FakeScheduler())
    monkeypatch.setattr(scheduler, "_published_count", fake_count)
    asyncio.run(scheduler._scheduled_run())
    assert len(added) == 1 and added[0]["kwargs"] == {"retry": False} and added[0]["trigger"] == "date"

    added.clear()
    counts = iter([740, 740])
    asyncio.run(scheduler._scheduled_run(retry=False))
    assert added == []

    counts = iter([740, 741])
    asyncio.run(scheduler._scheduled_run())
    assert added == []


def test_photo_crop_fills_the_screen_and_keeps_the_face():
    from prolific.shorts.nodes.image_generation import portrait_crop

    x0, y0, x1, y1 = portrait_crop(1500, 1000, 700, 900, 800)
    assert (y0, y1) == (0, 1000) and abs((x1 - x0) - 562) <= 1 and x0 <= 1050 and x1 >= 1350
    x0, _, x1, _ = portrait_crop(1500, 1000, 200, 900, 250)
    assert x0 + 0.2 * (x1 - x0) <= 375 <= x1
    x0, _, x1, _ = portrait_crop(1500, 1000, 0, 1000, 500)
    assert abs((x1 - x0) - 975) <= 1
    assert portrait_crop(1080, 1920, 0, 1000, 500) is None
    assert portrait_crop(640, 400, 300, 600, 450) is None


def test_word_times_come_from_the_voice():
    from prolific.services.tts import words_from_alignment

    text = "Goats beg. Really - yes!"
    times = [i * 0.1 for i in range(len(text))]
    words = words_from_alignment({
        "characters": list(text), "character_start_times_seconds": times,
        "character_end_times_seconds": [t + 0.1 for t in times],
    })
    assert [w for w, _, _ in words] == ["Goats", "beg.", "Really", "yes!"]
    assert words[0][1] == 0.0 and abs(words[0][2] - 0.5) < 1e-9 and abs(words[1][1] - 0.6) < 1e-9
    assert words_from_alignment({}) == []


def test_hook_text_shows_on_even_shorts_only(tmp_path):
    import sys

    from prolific.shorts.services.caption import show_hook_text

    sys.path.insert(0, "scripts")
    from wait_really_checkin import hook_text_groups

    assert [show_hook_text("alternate", n) for n in (776, 777, None)] == [True, False, False]
    assert show_hook_text("on", 777) and not show_hook_text("off", 776)
    videos = [{"id": v} for v in ("old", "39fGgr_WB0A", "n776", "n777", "n778")]
    assert hook_text_groups(videos) == {"n777": False, "n778": True}


def test_only_the_first_shot_is_picked_on_stopping_power(monkeypatch):
    import asyncio

    from prolific.shorts.nodes import stock_clip_sourcing as sourcing
    from prolific.shorts.services import clip_selector as cs

    asked = []

    class FakeModel:
        def with_structured_output(self, schema):
            return self

        async def ainvoke(self, messages, config=None):
            asked.append(messages[0].content[0]["text"])
            return cs.ClipScore(best_index=2, relevance_scores=[0.1, 0.9], reasoning="large and bright")

    class FakeService:
        def get_llm(self, *a, **k):
            return FakeModel()

        def get_model_name(self, *a):
            return "x"

        def _inject_date_context(self, messages):
            return messages

    async def thumb(url):
        return b"jpg"

    monkeypatch.setattr(cs, "get_llm_service", lambda: FakeService())
    monkeypatch.setattr(cs, "_download_thumbnail", thumb)
    clips = [cs.ClipCandidate(video_id=str(i), thumbnail_url="u") for i in range(2)]
    assert asyncio.run(cs.select_best_clip(clips, "a bee", "Bees count.", opening=True)) == 1
    assert asyncio.run(cs.select_best_clip(clips, "a bee", "Bees count.")) == 1
    assert "STOPPING POWER" in asked[0] and "relevance to the scene" not in asked[0]
    assert "STOPPING POWER" not in asked[1] and "relevance to the scene" in asked[1]
    assert all("SUBJECT RULE" in text for text in asked)
    assert "opening" in sourcing._search_and_select.__annotations__


def test_checkin_counts_slots_and_studio_shorts_apart(tmp_path):
    import json
    import sys
    from datetime import datetime
    from pathlib import Path
    from zoneinfo import ZoneInfo

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from wait_really_checkin import expected_slots, studio_ids

    et = ZoneInfo("America/New_York")
    assert expected_slots(datetime(2026, 12, 28, 0, 0, tzinfo=et), datetime(2026, 12, 29, 23, 0, tzinfo=et)) == 6
    assert expected_slots(datetime(2026, 12, 29, 0, 0, tzinfo=et), datetime(2026, 12, 30, 23, 0, tzinfo=et)) == 5
    log = tmp_path / "published.json"
    assert studio_ids(log) == set()
    log.write_text(json.dumps([{"id": "abc"}, {"id": "def"}]))
    assert studio_ids(log) == {"abc", "def"}

    segments = [CaptionSegment(word=w, start_time=i * 0.4, end_time=i * 0.4 + 0.35) for i, w in enumerate("Goats ask humans for help.".split())]
    service = CaptionService(api_key="x")
    with_hook = service.generate_dynamic_ass(segments, str(tmp_path / "a.ass"), hook_text="Goats ask {for} help", hook_end=2.0)
    without = service.generate_dynamic_ass(segments, str(tmp_path / "b.ass"))
    lines = [line for line in open(with_hook) if line.startswith("Dialogue") and ",Hook," in line]
    assert len(lines) == 1 and lines[0].strip().endswith("GOATS ASK FOR HELP") and "0:00:02.00" in lines[0]
    assert not [line for line in open(without) if line.startswith("Dialogue") and ",Hook," in line]


def test_best_photo_returns_the_url_it_used(monkeypatch, tmp_path):
    import asyncio

    from PIL import Image

    from prolific.shorts.nodes import image_generation as ig

    async def fake_load(url):
        return Image.new("RGB", (900, 1600) if "tall" in url else (1200, 400))

    async def fake_look(image, subject):
        return ig._PhotoLook(shows_subject="wrong" not in subject, left=0, right=1000, focus=500)

    monkeypatch.setattr(ig, "_load_web_image", fake_load)
    monkeypatch.setattr(ig, "_look_at_photo", fake_look)
    out = str(tmp_path / "p.png")
    assert asyncio.run(ig.fetch_best_photo(["wide", "tall"], out, "rat")) == "tall"
    assert Image.open(out).size == (1080, 1920)
    assert asyncio.run(ig.fetch_best_photo(["wide"], out, "rat")) == "wide"
    assert asyncio.run(ig.fetch_best_photo(["tall"], out, "wrong", verified_only=True)) == ""
    assert asyncio.run(ig.fetch_best_photo(["tall"], out, "wrong")) == "tall"


def test_trending_searches_are_reused_for_thirty_days(monkeypatch, tmp_path):
    import asyncio
    import json
    from types import SimpleNamespace

    from prolific.shorts.nodes import topic_selection as ts

    cache = tmp_path / "trending.json"
    monkeypatch.setattr(ts.settings, "shorts_trending_cache_path", str(cache))
    calls = []

    class FakeSearch:
        async def search(self, query, max_results, search_depth):
            calls.append(query)
            return [SimpleNamespace(title="Octopus", snippet="x" * 400, url="https://example.com/a")]

    first = asyncio.run(ts._cached_trending_search(FakeSearch(), "animals"))
    assert asyncio.run(ts._cached_trending_search(FakeSearch(), "animals")) == first and calls == ["animals"]
    old = json.loads(cache.read_text())
    old["animals"]["at"] -= 31 * 86400
    cache.write_text(json.dumps(old))
    asyncio.run(ts._cached_trending_search(FakeSearch(), "animals"))
    assert calls == ["animals", "animals"]


def test_schedule_spaces_shorts_five_hours_apart():
    assert settings.shorts_cron_hours == "10,15,20"
    assert _parse_schedule_hours() == [10, 15, 20]


def test_theme_cooldown_leaves_room_for_animals():
    assert settings.shorts_cluster_cooldown_days == 3


def _past(tags, days_ago=1):
    return PastTopicEmbedding(
        video_id="abc",
        topic="Coca-Cola is older than the country of Italy",
        title="Coca-Cola is older than the country of Italy",
        published_at=datetime.now(timezone.utc) - timedelta(days=days_ago),
        embedding=None,
        cluster_tags=tags,
    )


def test_cluster_gate_ignores_rotation_category_tags():
    past = [_past(["history-detail", "timeline-overlap"])]
    assert not check_cluster_overlap(["history-detail", "inventions"], past, cooldown_days=7).is_dupe
    assert check_cluster_overlap(["timeline-overlap"], past, cooldown_days=7).is_dupe
    assert not check_cluster_overlap(["timeline-overlap"], [_past(["timeline-overlap"], days_ago=9)], cooldown_days=7).is_dupe
    food_past = [_past(["inventions", "food-science"])]
    assert not check_cluster_overlap(["food-science", "legal-loopholes"], food_past, cooldown_days=3).is_dupe
    assert check_cluster_overlap(["food-science", "inventions"], food_past, cooldown_days=3).is_dupe


def _shot(seq, start, end, asset_type="stock_clip"):
    return ClipShot(sequence_number=seq, start_time=start, end_time=end, search_query=f"q{seq}", asset_type=asset_type)


def test_pace_shots_cuts_every_few_seconds_and_stays_contiguous():
    shots = [_shot(1, 0.2, 5.1), _shot(2, 5.1, 11.7), _shot(3, 11.7, 15.4, "web_image"), _shot(4, 15.4, 21.3)]
    word_starts = [round(0.2 + 0.35 * i, 2) for i in range(60)]
    paced = pace_shots(shots, word_starts, audio_duration=21.0)
    assert paced[0].start_time == 0.0
    assert paced[0].end_time - paced[0].start_time <= 2.6
    assert abs(paced[-1].end_time - 21.3) < 1e-9
    for a, b in zip(paced, paced[1:]):
        assert abs(a.end_time - b.start_time) < 1e-9
    for s in paced:
        length = s.end_time - s.start_time
        assert length >= 1.2
        if s.asset_type == "stock_clip":
            assert length <= 3.6
    assert [s.sequence_number for s in paced] == list(range(1, len(paced) + 1))
    assert any(s.asset_type == "web_image" and s.end_time - s.start_time > 3.6 for s in paced)


def test_pace_shots_merges_slivers():
    shots = [_shot(1, 0.0, 2.0), _shot(2, 2.0, 2.5), _shot(3, 2.5, 5.0)]
    paced = pace_shots(shots, [0.0, 1.0, 2.0, 2.5, 3.5], audio_duration=4.7)
    assert all(s.end_time - s.start_time >= 1.2 for s in paced)
    assert paced[-1].end_time == 5.0


def test_planned_clip_seconds_compensates_crossfade():
    assert planned_clip_seconds([2.0, 3.0, 2.5], crossfade=0.15, tail=0.5) == [2.15, 3.15, 3.0]
    assert planned_clip_seconds([]) == []


def test_hook_rules():
    assert hook_problem("Octopuses punch fish just because they're annoyed. Scientists filmed it.") == ""
    assert "words" in hook_problem("You could have taken a train to see the last Samurai while people were dying on the Oregon Trail.")
    assert "slow setup" in hook_problem("You think the guillotine is ancient history.")
    assert "slow setup" in hook_problem("Imagine a wasp that never forgets.")


def test_on_screen_hook_cleanup():
    assert clean_on_screen_hook("octopuses {hold} grudges", "") == "OCTOPUSES HOLD GRUDGES"
    assert clean_on_screen_hook("", "Wasps never forget a face. They hold grudges.") == "WASPS NEVER FORGET A FACE"
    assert clean_on_screen_hook("one two three four five six seven eight", "") == "ONE TWO THREE FOUR FIVE SIX SEVEN"
    assert clean_on_screen_hook("", "This sentence is far too long to ever fit on the screen as a hook.") == ""


def _segments(n, step=0.4):
    return [CaptionSegment(word=f"w{i}", start_time=i * step, end_time=i * step + 0.3) for i in range(n)]


def test_hook_display_window():
    assert hook_display_end(_segments(20), 6) == 2.3
    assert hook_display_end(_segments(20), 2) == 2.0
    assert hook_display_end(_segments(20), 12) == 3.2
    assert hook_display_end([], 5) == 3.2


def test_ass_file_carries_hook_only_when_given(tmp_path):
    service = CaptionService(api_key="test")
    with_hook = tmp_path / "with.ass"
    service.generate_ass_subtitles(_segments(8), str(with_hook), hook_text="OCTOPUSES HOLD GRUDGES", hook_end=2.5)
    text = with_hook.read_text()
    assert "Style: Hook," in text
    assert "Dialogue: 1,0:00:00.00,0:00:02.50,Hook,,0,0,0,,{\\fad(0,250)}OCTOPUSES HOLD GRUDGES" in text
    without_hook = tmp_path / "without.ass"
    service.generate_ass_subtitles(_segments(8), str(without_hook))
    assert ",Hook,," not in without_hook.read_text()


def test_scoreboard_ranks_winners_duds_and_themes():
    from prolific.shorts.services.scoreboard import format_scoreboard, rank_shorts

    rows = [{"title": f"Mid {i}", "views": 600 + i, "themes": ["inventions"]} for i in range(10)]
    rows += [
        {"title": "Octopus grudges", "views": 2600, "themes": ["animal-intelligence", "marine-life"]},
        {"title": "Crow faces", "views": 1800, "themes": ["animal-intelligence"]},
        {"title": "Mammoths and pyramids", "views": 18, "themes": ["timeline-overlap"]},
        {"title": "Samurai and trains", "views": 7, "themes": ["timeline-overlap", "history-detail"]},
    ]
    board = rank_shorts(rows)
    assert [r["title"] for r in board["winners"]] == ["Octopus grudges", "Crow faces"]
    assert [r["title"] for r in board["duds"]] == ["Samurai and trains", "Mammoths and pyramids"]
    assert board["winning_themes"][0][0] == "animal-intelligence"
    assert board["dead_themes"][0][0] == "timeline-overlap"
    assert all(t != "history-detail" for t, _ in board["dead_themes"])
    text = format_scoreboard(board, 60)
    assert "WHAT IS WORKING" in text and "WHAT IS DEAD" in text and "timeline comparisons" in text


def test_sound_design_places_whooshes_and_impact_without_riser():
    from prolific.shorts.services.audio_mix import payoff_time_from_script, plan_sfx
    from prolific.shorts.schemas import ShortScript

    events = plan_sfx([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0], payoff_time=10.5, duration=30.0)
    names = [(n, round(s, 2)) for n, s, _ in events]
    assert ("impact", 10.5) in names and not any(n == "riser" for n, _ in names)
    whooshes = [s for n, s in names if n == "whoosh"]
    assert whooshes == [3.88, 7.88, 11.88]
    script = ShortScript(hook="Octopuses punch fish.", setup="Scientists filmed it.")
    segs = [CaptionSegment(word=f"w{i}", start_time=i * 0.4, end_time=i * 0.4 + 0.3) for i in range(20)]
    assert round(payoff_time_from_script(script, segs), 3) == 2.4


def test_dynamic_captions_highlight_each_spoken_word():
    from prolific.shorts.services.caption import caption_groups, dynamic_caption_events

    segs = [CaptionSegment(word=w, start_time=i * 0.4, end_time=i * 0.4 + 0.3)
            for i, w in enumerate("Bees play ball. Ants farm fungi".split())]
    assert [[s.word for s in g] for g in caption_groups(segs)] == [["Bees", "play", "ball."], ["Ants", "farm", "fungi"]]
    events = dynamic_caption_events(segs, CaptionService._seconds_to_ass_time)
    assert len(events) == 6
    assert "\\fscx86" in events[0] and "{\\c&H0000E1FF&}BEES{\\c&H00FFFFFF&} PLAY BALL" in events[0]
    assert "BEES PLAY {\\c&H0000E1FF&}BALL{\\c&H00FFFFFF&}" in events[2]
    assert "\\fscx86" not in events[1]
    long_words = [CaptionSegment(word=w, start_time=i * 0.4, end_time=i * 0.4 + 0.3)
                  for i, w in enumerate("Octopuses punch fish.".split())]
    assert [[s.word for s in g] for g in caption_groups(long_words)] == [["Octopuses", "punch"], ["fish."]]


def test_motion_filter_zooms_in_and_out():
    from prolific.shorts.nodes.video_assembly import motion_filter

    assert motion_filter(2.0, None) == ""
    zoom_in = motion_filter(2.0, "in")
    assert "eval=frame" in zoom_in and "crop=1080:1920" in zoom_in and "min(t/2.000\\,1)" in zoom_in
    assert "(1-min(t/2.000\\,1))" in motion_filter(2.0, "out")


def test_real_clip_guardrails():
    from prolific.shorts.services.money_shot import excerpt_window, is_blocked_source

    assert is_blocked_source("BBC Earth", "")
    assert is_blocked_source("Nat Geo WILD", "")
    assert is_blocked_source("Some Guy", "For licensing contact licensing@viralhog.com")
    assert not is_blocked_source("EarthSky", "Watch octopuses punch fish")
    assert not is_blocked_source("Creativity Lab", "")
    assert excerpt_window(10.0, 60.0, 5.0) == (8.25, 5.0)
    assert excerpt_window(1.0, 60.0, 5.0) == (0.0, 5.0)
    assert excerpt_window(58.0, 60.0, 5.0) == (55.0, 5.0)
    assert excerpt_window(2.0, 3.0, 5.0) == (0.0, 3.0)


def test_dynamic_captions_never_overlap():
    from prolific.shorts.services.caption import dynamic_caption_events

    segs = [
        CaptionSegment(word="as", start_time=10.0, end_time=10.2),
        CaptionSegment(word="a", start_time=10.2, end_time=10.3),
        CaptionSegment(word="compass", start_time=10.3, end_time=10.8),
        CaptionSegment(word="to", start_time=10.75, end_time=10.9),
        CaptionSegment(word="map", start_time=10.7, end_time=11.1),
    ]
    events = dynamic_caption_events(segs, lambda s: f"{s:.3f}")
    spans = [(float(e.split(",")[1]), float(e.split(",")[2])) for e in events]
    for (s0, e0), (s1, e1) in zip(spans, spans[1:]):
        assert s1 >= e0 and e1 > s1


def test_web_images_skip_watermarked_stock_sites():
    from prolific.shorts.nodes.image_generation import is_watermarked_source

    assert is_watermarked_source("https://image.shutterstock.com/image-vector/germs-260nw-123.jpg")
    assert is_watermarked_source("https://media.gettyimages.com/id/1/photo.jpg")
    assert not is_watermarked_source("https://upload.wikimedia.org/wikipedia/commons/a/ab/Toilet.jpg")


def test_candidate_vetting_skips_reuploads_and_managed_content():
    from prolific.shorts.services.money_shot import is_reupload, vet_candidate

    def item(title="Octopus hunting at night", description="Filmed on a night dive in Bali.", channel="Reef Diver",
             license="creativeCommon", licensed=False):
        return {"snippet": {"title": title, "description": description, "channelTitle": channel},
                "status": {"license": license}, "contentDetails": {"licensedContent": licensed}}

    assert vet_candidate(item(), "creativeCommon") == ""
    assert vet_candidate(item(license="youtube"), "creativeCommon") == "license is not creativeCommon"
    assert vet_candidate(item(licensed=True), "creativeCommon") == "managed by a Content ID partner"
    assert vet_candidate(item(channel="BBC Earth"), "creativeCommon") == "blocked source"
    assert vet_candidate(item(description="Planet Earth II clip, all credit to the BBC"), "creativeCommon") == "looks like a re-upload"
    assert vet_candidate(item(license="youtube"), "any") == ""
    assert is_reupload("Top 10 craziest octopus moments", "")
    assert is_reupload("Octopus", "I do not own this footage")
    assert is_reupload("Octopus", "Credit: @someone")
    assert is_reupload("Octopus", "© 2024 Ocean Films")
    assert not is_reupload("A new discovery: octopus throws shells", "Filmed by our lab team in Sydney")


def test_proxy_port_is_picked_per_download(monkeypatch):
    from prolific.shorts.services import clip_downloader as cd

    monkeypatch.setattr(cd.settings, "ytdlp_proxy", "http://u:p@gw.example.com:{port}")
    monkeypatch.setattr(cd.settings, "ytdlp_proxy_ports", "10000-10002")
    downloader = cd.ClipDownloader.__new__(cd.ClipDownloader)
    seen = {downloader._proxy_args()[1] for _ in range(60)}
    assert seen <= {f"http://u:p@gw.example.com:{p}" for p in (10000, 10001, 10002)} and len(seen) > 1
    monkeypatch.setattr(cd.settings, "ytdlp_proxy", "")
    assert downloader._proxy_args() == []


def test_money_shot_skips_reposters_and_falls_back_to_the_subject(monkeypatch, tmp_path):
    import asyncio

    from prolific.shorts.services import money_shot as ms

    cands = [
        {"url": "u1", "title": "t1", "creator": "Daily Funny Pets", "channel_id": "c1", "license_kind": "cc"},
        {"url": "u2", "title": "t2", "creator": "Zoo A", "channel_id": "c2", "license_kind": "cc"},
        {"url": "u3", "title": "t3", "creator": "Zoo B", "channel_id": "c3", "license_kind": "cc"},
    ]
    downloads, cuts = [], []

    async def search(query, video_license, video_duration="short"):
        if video_duration != "short":
            return []
        return cands if video_license == "creativeCommon" else []

    async def own(cand):
        return cand["channel_id"] != "c1"

    class Downloader:
        async def download_source(self, url, output_dir, filename):
            downloads.append(url)
            path = tmp_path / f"{filename}.mp4"
            path.write_bytes(b"x")
            return str(path)

    async def locate(desc, strip, n, subject=""):
        return False, 2, True, "© Zoo A"

    async def cut(src, out, start, seconds):
        cuts.append((src, start))
        return True

    monkeypatch.setattr(ms.settings, "shorts_money_shot_enabled", True)
    monkeypatch.setattr(ms.settings, "shorts_money_shot_license", "cc_only")
    monkeypatch.setattr(ms, "_own_channel_id", lambda: "own")
    monkeypatch.setattr(ms, "_search_candidates", search)
    monkeypatch.setattr(ms, "_uploader_films_own_footage", own)
    monkeypatch.setattr(ms, "_frames_strip", lambda path, num_frames=6: ("strip", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    monkeypatch.setattr(ms, "_locate_event", locate)
    monkeypatch.setattr(ms, "_probe_duration", lambda path: 30.0)
    monkeypatch.setattr(ms, "_cut_portrait", cut)
    import prolific.shorts.services.clip_downloader as cd
    monkeypatch.setattr(cd, "get_clip_downloader", lambda: Downloader())

    result = asyncio.run(ms.find_verified_clip("q", "jacana fighting", str(tmp_path), "clip_03", 3.0, max_candidates=2))
    assert downloads == ["u2", "u3"]
    assert result is not None and result.match == "subject" and result.creator == "Zoo A"
    assert len(cuts) == 1 and cuts[0][0].endswith("clip_03_ms1.mp4")
    assert not (tmp_path / "clip_03_ms1.mp4").exists() and not (tmp_path / "clip_03_ms2.mp4").exists()


def test_burned_in_marks_must_name_the_uploader():
    from prolific.shorts.services.money_shot import same_owner

    assert same_owner("", "Anyone")
    assert same_owner("Elizabeth II NP, January 2025 © Pascal Vagner", "Pascal Vagner")
    assert same_owner("@reefdiver", "Reef Diver")
    assert same_owner("Elephant Listening Project", "ElephantListenProj")
    assert not same_owner("African Jacana (Actophilornis africanus)", "Pascal Vagner")
    assert not same_owner("@THEFISHINGMUTTS", "Stella & Chewy's")
    assert not same_owner("ViralHog", "Bob Smith")


def test_letterbox_bars_are_detected(tmp_path):
    import asyncio
    import shutil
    import subprocess

    from prolific.shorts.services.money_shot import _detect_crop

    src = tmp_path / "boxed.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30", "-t", "2",
         "-vf", "pad=640:480:0:60:black", "-pix_fmt", "yuv420p", "-y", str(src)],
        check=True,
    )
    assert asyncio.run(_detect_crop(shutil.which("ffmpeg"), str(src), 0.0, 2.0)) == (640, 360, 0, 60)


def test_fair_use_guardrails_cooldown_cap_and_no_repeat(monkeypatch, tmp_path):
    import asyncio
    from datetime import datetime, timedelta

    from prolific.shorts.services import money_shot as ms

    monkeypatch.setattr(ms.settings, "shorts_history_db_path", str(tmp_path / "shorts_history.sqlite"))
    monkeypatch.setattr(ms, "_own_channel_id", lambda: "")
    ms.record_fair_use_source("old", now=datetime.utcnow() - timedelta(days=40))
    ms.record_fair_use_source("recent", now=datetime.utcnow() - timedelta(days=3))
    assert ms.recent_fair_use_channels() == {"recent"}

    searched = []

    async def search(query, video_license, video_duration="short"):
        if video_duration != "short":
            return []
        searched.append(video_license)
        if video_license == "creativeCommon":
            return []
        return [
            {"url": "f1", "title": "t", "creator": "Recent", "channel_id": "recent", "license_kind": "fair_use"},
            {"url": "f2", "title": "t", "creator": "Used Here", "channel_id": "c2", "license_kind": "fair_use"},
            {"url": "f3", "title": "t", "creator": "Fresh", "channel_id": "c3", "license_kind": "fair_use"},
        ]

    async def own(cand):
        return True

    downloads = []

    class Downloader:
        async def download_source(self, url, output_dir, filename):
            downloads.append(url)
            path = tmp_path / f"{filename}.mp4"
            path.write_bytes(b"x")
            return str(path)

    async def locate(desc, strip, n, subject=""):
        return True, 1, True, ""

    async def cut(src, out, start, seconds):
        return True

    monkeypatch.setattr(ms.settings, "shorts_money_shot_enabled", True)
    monkeypatch.setattr(ms.settings, "shorts_money_shot_license", "fair_use")
    monkeypatch.setattr(ms, "_search_candidates", search)
    monkeypatch.setattr(ms, "_uploader_films_own_footage", own)
    monkeypatch.setattr(ms, "_frames_strip", lambda path, num_frames=6: ("strip", [1.0, 2.0]))
    monkeypatch.setattr(ms, "_locate_event", locate)
    monkeypatch.setattr(ms, "_probe_duration", lambda path: 30.0)
    monkeypatch.setattr(ms, "_cut_portrait", cut)
    import prolific.shorts.services.clip_downloader as cd
    monkeypatch.setattr(cd, "get_clip_downloader", lambda: Downloader())

    result = asyncio.run(ms.find_verified_clip("q", "e", str(tmp_path), "clip_01", 3.0, exclude_urls={"f2"}))
    assert downloads == ["f3"] and result.creator == "Fresh" and result.license_kind == "fair_use"
    assert "c3" in ms.recent_fair_use_channels()

    searched.clear()
    assert asyncio.run(ms.find_verified_clip("q", "e", str(tmp_path), "clip_02", 3.0, allow_fair_use=False)) is None
    assert searched == ["creativeCommon"]


def test_fair_use_event_beats_cc_subject_only(monkeypatch, tmp_path):
    import asyncio

    from prolific.shorts.services import money_shot as ms

    async def search(query, video_license, video_duration="short"):
        if video_duration != "short":
            return []
        if video_license == "creativeCommon":
            return [{"url": "cc1", "title": "t", "creator": "Birder", "channel_id": "a", "license_kind": "cc"},
                    {"url": "cc2", "title": "t", "creator": "Zoo", "channel_id": "b", "license_kind": "cc"}]
        return [{"url": "fu1", "title": "t", "creator": "Filmer", "channel_id": "c", "license_kind": "fair_use"}]

    async def own(cand):
        return True

    downloads = []

    class Downloader:
        async def download_source(self, url, output_dir, filename):
            downloads.append(url)
            path = tmp_path / f"{filename}.mp4"
            path.write_bytes(b"x")
            return str(path)

    async def locate(desc, strip, n, subject=""):
        shows = downloads[-1] == "fu1"
        return shows, 1, True, ""

    async def cut(src, out, start, seconds):
        return True

    monkeypatch.setattr(ms.settings, "shorts_money_shot_enabled", True)
    monkeypatch.setattr(ms.settings, "shorts_money_shot_license", "fair_use")
    monkeypatch.setattr(ms.settings, "shorts_history_db_path", str(tmp_path / "shorts_history.sqlite"))
    monkeypatch.setattr(ms, "_own_channel_id", lambda: "")
    monkeypatch.setattr(ms, "_search_candidates", search)
    monkeypatch.setattr(ms, "_uploader_films_own_footage", own)
    monkeypatch.setattr(ms, "_frames_strip", lambda path, num_frames=6: ("strip", [1.0, 2.0]))
    monkeypatch.setattr(ms, "_locate_event", locate)
    monkeypatch.setattr(ms, "_probe_duration", lambda path: 30.0)
    monkeypatch.setattr(ms, "_cut_portrait", cut)
    import prolific.shorts.services.clip_downloader as cd
    monkeypatch.setattr(cd, "get_clip_downloader", lambda: Downloader())

    result = asyncio.run(ms.find_verified_clip("q", "crows gather around a dead crow", str(tmp_path), "clip_05", 3.0))
    assert downloads == ["cc1", "fu1"]
    assert result.match == "event" and result.license_kind == "fair_use" and result.creator == "Filmer"
    assert not list(tmp_path.glob("clip_05_ms*"))


def test_scene_text_is_the_words_spoken_during_the_shot():
    from prolific.shorts.nodes.stock_clip_sourcing import spoken_words
    from prolific.shorts.schemas import VisualAsset

    words = [CaptionSegment(word=w, start_time=i * 0.5, end_time=i * 0.5 + 0.4)
             for i, w in enumerate("Cows have best friends and panic when farmers pull them apart".split())]
    shot = VisualAsset(sequence_number=6, narration_start=3.0, narration_end=5.5, search_query="cow running to fence")
    assert spoken_words(words, shot) == "when farmers pull them apart"
    dict_words = [{"word": "hello", "start_time": 0.0}]
    empty_shot = VisualAsset(sequence_number=1, narration_start=9.0, narration_end=10.0, search_query="stock query")
    assert spoken_words(dict_words, empty_shot) == "stock query"


def test_fallback_query_is_searched_before_settling_for_the_subject(monkeypatch, tmp_path):
    import asyncio

    from prolific.shorts.services import money_shot as ms

    async def search(query, video_license, video_duration="short"):
        if video_duration != "short":
            return []
        if video_license != "creativeCommon":
            return []
        if query == "cow separated from friend":
            return [{"url": "m1", "title": "t", "creator": "Farm", "channel_id": "a", "license_kind": "cc"}]
        return [{"url": "f1", "title": "t", "creator": "Sanctuary", "channel_id": "b", "license_kind": "cc"}]

    async def own(cand):
        return True

    downloads = []

    class Downloader:
        async def download_source(self, url, output_dir, filename):
            downloads.append(url)
            path = tmp_path / f"{filename}.mp4"
            path.write_bytes(b"x")
            return str(path)

    async def locate(desc, strip, n, subject=""):
        return downloads[-1] == "f1", 1, True, ""

    async def cut(src, out, start, seconds):
        return True

    monkeypatch.setattr(ms.settings, "shorts_money_shot_enabled", True)
    monkeypatch.setattr(ms.settings, "shorts_money_shot_license", "cc_only")
    monkeypatch.setattr(ms.settings, "shorts_history_db_path", str(tmp_path / "shorts_history.sqlite"))
    monkeypatch.setattr(ms, "_own_channel_id", lambda: "")
    monkeypatch.setattr(ms, "_search_candidates", search)
    monkeypatch.setattr(ms, "_uploader_films_own_footage", own)
    monkeypatch.setattr(ms, "_frames_strip", lambda path, num_frames=6: ("strip", [1.0, 2.0]))
    monkeypatch.setattr(ms, "_locate_event", locate)
    monkeypatch.setattr(ms, "_probe_duration", lambda path: 30.0)
    monkeypatch.setattr(ms, "_cut_portrait", cut)
    import prolific.shorts.services.clip_downloader as cd
    monkeypatch.setattr(cd, "get_clip_downloader", lambda: Downloader())

    result = asyncio.run(ms.find_verified_clip(
        "cow separated from friend", "a cow is led away while her friend calls", str(tmp_path), "clip_06", 3.0,
        fallback_query="cows crying for each other",
    ))
    assert downloads == ["m1", "f1"] and result.match == "event" and result.creator == "Sanctuary"


def test_storyboard_grid_reads_tiles_at_the_right_times(tmp_path):
    from PIL import Image

    from prolific.shorts.services.money_shot import _storyboard_grid

    sprite = Image.new("RGB", (3 * 48, 3 * 27))
    for k in range(9):
        r, c = divmod(k, 3)
        sprite.paste((k * 25, 0, 0), (c * 48, r * 27, (c + 1) * 48, (r + 1) * 27))
    urls = []
    for j in range(2):
        path = tmp_path / f"sprite{j}.jpg"
        sprite.save(path)
        urls.append({"url": path.as_uri(), "duration": 18.0})
    info = {"duration": 36.0, "formats": [
        {"format_id": "sb0", "width": 48, "height": 27, "rows": 3, "columns": 3, "fps": 0.5, "fragments": urls},
        {"format_id": "137", "width": 1920},
    ]}
    grid, times = _storyboard_grid(info, num_frames=6, per_row=3)
    assert grid and len(times) == 6
    assert times == sorted(times) and all(0 <= t <= 36 for t in times)
    assert all(abs((t % 18) % 2) < 1e-6 for t in times)


def test_long_video_moment_is_found_from_thumbnails_and_cut(monkeypatch, tmp_path):
    import asyncio

    from prolific.shorts.services import money_shot as ms

    async def search(query, video_license, video_duration="short"):
        if video_duration == "medium" and video_license == "creativeCommon":
            return [{"url": "long1", "title": "Karma's Reunion", "creator": "Gentle Barn", "channel_id": "g", "license_kind": "cc"}]
        return []

    async def own(cand):
        return True

    sections = []

    class Downloader:
        async def video_info(self, url):
            return {"duration": 281.0, "formats": [], "webpage_url": url}, "http://proxy:1"

        async def download_section(self, info, proxy, output_dir, filename, start, end):
            sections.append((info["webpage_url"], round(start, 1), round(end, 1)))
            path = tmp_path / f"{filename}_sec.mp4"
            path.write_bytes(b"x")
            return str(path)

    async def locate(desc, strip, n, subject=""):
        return True, 2, True, ""

    cuts = []

    async def cut(src, out, start, seconds):
        cuts.append((start, seconds))
        return True

    monkeypatch.setattr(ms.settings, "shorts_money_shot_enabled", True)
    monkeypatch.setattr(ms.settings, "shorts_money_shot_license", "cc_only")
    monkeypatch.setattr(ms.settings, "shorts_history_db_path", str(tmp_path / "shorts_history.sqlite"))
    monkeypatch.setattr(ms, "_own_channel_id", lambda: "")
    monkeypatch.setattr(ms, "_search_candidates", search)
    monkeypatch.setattr(ms, "_uploader_films_own_footage", own)
    monkeypatch.setattr(ms, "_storyboard_grid", lambda info, proxy="": ("grid", [10.0, 120.0, 200.0]))
    monkeypatch.setattr(ms, "_frames_strip", lambda path, num_frames=6: ("strip", [1.0, 3.0, 5.0]))
    monkeypatch.setattr(ms, "_locate_event", locate)
    monkeypatch.setattr(ms, "_probe_duration", lambda path: 8.0)
    monkeypatch.setattr(ms, "_cut_portrait", cut)
    import prolific.shorts.services.clip_downloader as cd
    monkeypatch.setattr(cd, "get_clip_downloader", lambda: Downloader())

    result = asyncio.run(ms.find_verified_clip("cows reunited", "two cows run to each other", str(tmp_path), "clip_14", 3.0))
    assert result is not None and result.match == "event" and result.creator == "Gentle Barn"
    assert sections == [("long1", 116.85, 125.85)] or sections == [("long1", 116.8, 125.8)] or sections == [("long1", 116.9, 125.9)]
    assert not (tmp_path / "clip_14_lv1_sec.mp4").exists()


def test_candidate_search_uses_web_results_and_one_vetting_call(monkeypatch):
    import asyncio

    from prolific.shorts.services import money_shot as ms

    calls = {"search": 0, "videos": 0}

    def item(vid, license, licensed=False, desc="Filmed at our farm."):
        return {"id": vid, "snippet": {"title": f"t {vid}", "description": desc, "channelTitle": f"ch {vid}", "channelId": f"c{vid}"},
                "status": {"license": license}, "contentDetails": {"licensedContent": licensed}}

    class Req:
        def __init__(self, payload):
            self.payload = payload

        def execute(self):
            return self.payload

    class Videos:
        def list(self, part, id):
            calls["videos"] += 1
            pool = {"a": item("a", "creativeCommon"), "b": item("b", "youtube"), "c": item("c", "youtube", licensed=True),
                    "d": item("d", "youtube")}
            return Req({"items": [pool[v] for v in id.split(",") if v in pool]})

    class Search:
        def list(self, **kw):
            calls["search"] += 1
            return Req({"items": [{"id": {"videoId": "d"}}]})

    class Client:
        def videos(self):
            return Videos()

        def search(self):
            return Search()

    monkeypatch.setattr(ms, "_get_search_client", lambda: Client())

    async def web(query, cc_only, limit=30):
        return [{"id": "a", "duration": 50}, {"id": "b", "duration": 120}, {"id": "c", "duration": 90},
                {"id": "d", "duration": 600}, {"id": "e", "duration": None}]

    monkeypatch.setattr(ms, "_web_search", web)
    short_any = asyncio.run(ms._search_candidates("q", "any"))
    assert [(c["url"][-1], c["license_kind"]) for c in short_any] == [("a", "cc"), ("b", "fair_use")]
    medium_any = asyncio.run(ms._search_candidates("q", "any", video_duration="medium"))
    assert [c["url"][-1] for c in medium_any] == ["d"]
    assert calls["search"] == 0

    async def web_down(query, cc_only, limit=30):
        return None

    monkeypatch.setattr(ms, "_web_search", web_down)
    fallback = asyncio.run(ms._search_candidates("q", "any"))
    assert [c["url"][-1] for c in fallback] == ["d"] and calls["search"] == 1


def test_explainer_titles_and_subject_pool_helpers(monkeypatch, tmp_path):
    import asyncio

    from prolific.shorts.nodes import stock_clip_sourcing as scs
    from prolific.shorts.services import money_shot as ms

    def item(title):
        return {"snippet": {"title": title, "description": "", "channelTitle": "Somebody"},
                "status": {"license": "youtube"}, "contentDetails": {"licensedContent": False}}

    assert ms.vet_candidate(item("Why Plane Windows Are Never Square"), "any") == "explainer title (another facts channel)"
    assert ms.vet_candidate(item("This Is Why Airplane Windows Look Round"), "any") == "explainer title (another facts channel)"
    assert ms.vet_candidate(item("Fatigue test and sample failure"), "any") == ""
    assert ms.vet_candidate(item("Karma's Reunion at the sanctuary"), "any") == ""

    assert scs.mentions_subject("jacana walking on lily pads", "African jacana")
    assert scs.mentions_subject("naked mole rats huddling in a tunnel", "naked mole rat")
    assert not scs.mentions_subject("people separate the herd", "naked mole rat")
    assert not scs.mentions_subject("generic river sunset", "jacana")

    windows = ms.pool_windows(60.0, 3.0, [(10.0, 6.0)])
    assert windows and all(w + 3.5 <= 10.0 or w >= 16.5 for w in windows)
    assert ms.pool_windows(4.0, 3.0, [(0.0, 4.0)]) == []

    cuts = []

    async def fake_cut(src, out, start, seconds, subject):
        cuts.append((src, start))
        return start > 20

    monkeypatch.setattr(ms, "cut_pool_window", fake_cut)
    pool = [{"path": "a.mp4", "seconds": 60.0, "creator": "Birder", "used": [(5.0, 6.0)]}]
    creator = asyncio.run(scs._cut_from_pool(pool, str(tmp_path / "clip_09.mp4"), 2.0, "jacana"))
    assert creator == "Birder" and len(pool[0]["used"]) == 2 and pool[0]["used"][-1][0] > 20
    assert len(cuts) == 2


def test_subject_pool_rotates_sources(monkeypatch, tmp_path):
    import asyncio

    from prolific.shorts.nodes import stock_clip_sourcing as scs
    from prolific.shorts.services import money_shot as ms

    async def fake_cut(src, out, start, seconds, subject):
        return True

    monkeypatch.setattr(ms, "cut_pool_window", fake_cut)
    pool = [{"path": "a.mp4", "seconds": 60.0, "creator": "A", "used": [(5.0, 6.0)]},
            {"path": "b.mp4", "seconds": 60.0, "creator": "B", "used": [(5.0, 6.0)]}]
    got = [asyncio.run(scs._cut_from_pool(pool, str(tmp_path / f"c{i}.mp4"), 2.0, "cow")) for i in range(5)]
    assert got == ["A", "B", "A", "B", ""]


def test_stock_sellers_only_allowed_when_cc():
    from prolific.shorts.services.money_shot import vet_candidate

    def item(channel, license):
        return {"snippet": {"title": "Spider wraps a gift", "description": "", "channelTitle": channel},
                "status": {"license": license}, "contentDetails": {"licensedContent": False}}

    assert vet_candidate(item("Patrick Cooper Stock Footage", "youtube"), "any") == "stock footage seller (not CC)"
    assert vet_candidate(item("Dollar Stock Video", "creativeCommon"), "any") == ""
    assert vet_candidate(item("Africa Gómez", "youtube"), "any") == ""


def test_fact_check_applies_fixes_and_keeps_script_when_clean(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from prolific.shorts.nodes import script_writing as sw

    class Search:
        async def search(self, query, max_results, search_depth):
            return [SimpleNamespace(title="Cocoa butter", snippet="Cocoa butter is the fat of the cocoa bean.", url="https://x")]

    replies = []

    class LLM:
        async def invoke_with_structured_output(self, messages, output_schema, tier, temperature):
            return replies.pop(0)

    import prolific.services.web_search as ws
    monkeypatch.setattr(ws, "get_web_search_service", lambda: Search())
    monkeypatch.setattr(sw, "get_llm_service", lambda: LLM())
    script = sw.ScriptOutput(hook="White chocolate contains zero chocolate components.", setup="s.", value_body="v.", cta_loop="c.")

    replies.append(sw.FactCheckOutput(fixes=["was: zero chocolate components now: zero cocoa solids because: cocoa butter"],
                                      hook="White chocolate contains zero cocoa solids.", setup="s.", value_body="v.", cta_loop="c."))
    fixed, fixes = asyncio.run(sw.fact_check_script("white chocolate", script))
    assert fixed.hook == "White chocolate contains zero cocoa solids." and len(fixes) == 1

    replies.append(sw.FactCheckOutput(fixes=[], hook=script.hook, setup="s.", value_body="v.", cta_loop="c."))
    same, none = asyncio.run(sw.fact_check_script("white chocolate", script))
    assert same is script and none == []


def test_titles_lose_sequel_markers():
    from prolific.shorts.nodes.metadata_generation import TITLE_RULES, strip_sequel_marker

    assert strip_sequel_marker("Orcas Wear Dead Fish as Hats? (Part 2)") == "Orcas Wear Dead Fish as Hats?"
    assert strip_sequel_marker("Part 2: The Secret Elephant Code for Deadly Bee Attacks") == "The Secret Elephant Code for Deadly Bee Attacks"
    assert strip_sequel_marker("The Impossible Physics of Wombat Cubes: Part 2") == "The Impossible Physics of Wombat Cubes"
    assert strip_sequel_marker("Vampire Bats Adopt Orphans? The Selfless Truth (Part II)") == "Vampire Bats Adopt Orphans? The Selfless Truth"
    assert strip_sequel_marker("The Genius Reason Stop Signs Are Octagons") == "The Genius Reason Stop Signs Are Octagons"
    assert strip_sequel_marker("Part Two") == "Part Two"
    assert "Part 2" in TITLE_RULES and "must match the script" in TITLE_RULES and "blunt" in TITLE_RULES


def test_api_search_fallback_is_capped_per_day():
    from prolific.shorts.services import money_shot as ms

    ms._API_SEARCH_TIMES.clear()
    allowed = [ms.api_search_allowed(now=1000.0 + i) for i in range(8)]
    assert allowed == [True] * ms.API_SEARCHES_PER_DAY + [False, False]
    assert ms.api_search_allowed(now=1000.0 + 86400 + 10)
    ms._API_SEARCH_TIMES.clear()


def test_health_danger_and_space_topics_are_banned():
    from prolific.services.topic_dedup import banned_topic_reason

    assert banned_topic_reason("Your coffee creamer is a literal fire hazard")
    assert banned_topic_reason("Ketchup was actually sold as medicine")
    assert banned_topic_reason("It rains diamonds on these planets")
    assert banned_topic_reason("Why 1800s toilets could actually explode")
    assert banned_topic_reason("Grapefruit can actually kill you if you take common meds")
    assert banned_topic_reason("Tonic water contains a malaria remedy that glows blue")
    assert banned_topic_reason("American chocolate contains a chemical found in human vomit")
    assert banned_topic_reason("Maned wolf urine smells exactly like high grade marijuana")
    assert not banned_topic_reason("Ice cream contains seaweed to stay smooth")
    assert not banned_topic_reason("Manatees fart to survive")
    assert not banned_topic_reason("Orcas kill great white sharks for one organ")
    assert not banned_topic_reason("Your strawberry yogurt contains crushed insects")
    assert not banned_topic_reason("Cured hams hang for two years before you eat them")
    assert not banned_topic_reason("The balloon army that fooled the Nazis")
    assert not banned_topic_reason("Pigs are actually cleaner than your pet dog")


def test_title_with_a_banned_word_is_written_again(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from prolific.shorts.nodes import metadata_generation as mg

    titles = iter(["The Secret Medical Reason Your Drink Glows Blue", "Why Your Tonic Water Glows Blue"])

    class FakeLLM:
        async def invoke_with_structured_output(self, **kwargs):
            return mg.MetadataOutput(title=next(titles), description="d", tags=["a"])

    monkeypatch.setattr(mg, "get_llm_service", lambda: FakeLLM())
    state = {"script": SimpleNamespace(full_text="Tonic water glows blue."), "topic": "Tonic water glows blue", "niche": "curiosity"}
    out = asyncio.run(mg.metadata_generation_node(state))
    assert out["video_metadata"].title == "Why Your Tonic Water Glows Blue"


def test_species_check_picks_the_first_candidate_that_shows_the_animal():
    import asyncio

    from prolific.shorts.nodes.stock_clip_sourcing import pick_verified_candidate

    cands = [{"thumbnail_url": "mouse"}, {"thumbnail_url": "squirrel"}, {"thumbnail_url": "rat"}, {"thumbnail_url": ""}]
    seen = []

    async def check(url, subject):
        seen.append(url)
        return url == subject

    assert asyncio.run(pick_verified_candidate(cands, 1, "rat", check)) == 2
    assert seen == ["squirrel", "mouse", "rat"]
    assert asyncio.run(pick_verified_candidate(cands[:2], 0, "rat", check)) is None
