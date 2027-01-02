"""Unit tests for the pure-logic parts: signals, detector, window, captions,
rank parsing, slot picking and chat parsing. No network or GPU needed."""
import numpy as np
import pytest

from clipforge.capture.chat import parse_twitch_line
from clipforge.detect.detector import MomentDetector, calibrate_threshold
from clipforge.pipeline.quality import check_quality
from clipforge.pipeline.rank import RankContext, parse_rank_json
from clipforge.pipeline.transcribe import Word
from clipforge.pipeline.window import refine_window, sentence_starts
from clipforge.render.captions import apply_glossary, ass_color, ass_time, build_ass, chunk_words
from clipforge.render.facecam import FaceResult, classify_faces
from clipforge.render.render import choose_layout, video_filter
from clipforge.detect.signals import ChatSignal, SignalEngine, fuse, normalize_chat, robust_z
from clipforge.watch import LiveStatus
from clipforge.watch.live import pick_slots

TOKENS = {"KEKW": 1.0, "NO WAY": 1.5, "CLIP IT": 2.5, "W": 0.6}
WEIGHTS = {"chat": 0.5, "audio": 0.3, "motion": 0.2}


# ---- signals ----

def test_normalize_chat_collapses_repeats():
    assert normalize_chat("NOOOOO!!!") == "NO!"
    assert normalize_chat("kekw   KEKW") == "KEKW KEKW"


def test_robust_z_ignores_past_spikes():
    history = np.array([10.0] * 100 + [500.0] * 3)
    assert robust_z(history, 60.0, floor=1.0) > 5
    assert robust_z(np.array([1.0] * 5), 100.0, floor=1.0) == 0.0  # too little history


def test_chat_signal_rewards_hype_and_sameness():
    plain, hype = ChatSignal(TOKENS), ChatSignal(TOKENS)
    for i in range(10):
        plain.add(5.0, f"message number {i}")
        hype.add(5.0, "NO WAY")
    assert hype.raw(5) > plain.raw(5) * 2
    assert plain.raw(99) == 0.0


def test_fuse_clips_negatives_and_adds_combo_bonus():
    assert fuse(-5, 4, 0, WEIGHTS) == pytest.approx(1.2)
    assert fuse(4, 4, 0, WEIGHTS) == pytest.approx((2.0 + 1.2) * 1.3)


def make_engine(spike_at: int, n: int = 600) -> SignalEngine:
    rng = np.random.default_rng(1)
    engine = SignalEngine(TOKENS, WEIGHTS, 300)
    engine.add_audio(0, -30 + rng.normal(0, 1.0, n))
    engine.add_motion(0, 2 + rng.normal(0, 0.3, n))
    for sec in range(n):
        for _ in range(3):
            engine.add_chat(sec + 0.5, f"just chatting {rng.integers(1000)}")
    for sec in range(spike_at, spike_at + 6):
        engine.audio[sec] = -8.0
        engine.motion[sec] = 12.0
        for _ in range(40):
            engine.add_chat(sec + 0.2, "NO WAY")
    return engine


def test_engine_hype_spikes_only_at_the_moment():
    engine = make_engine(400)
    hype = [engine.hype(s) for s in range(600)]
    assert max(hype[400:406]) > 6
    assert max(hype[100:390]) < 3


def test_engine_without_chat_still_detects():
    engine = make_engine(400)
    engine.has_chat = False
    assert max(engine.hype(s) for s in range(398, 406)) > 3


# ---- detector ----

def run_detector(values: list[float], **kw) -> list:
    det = MomentDetector(3.0, settle_seconds=6, cooldown_seconds=90, min_session_age_s=10, **kw)
    return [t for i, v in enumerate(values) if (t := det.on_tick(i, v))]


def test_detector_emits_one_trigger_per_moment():
    values = [0.5] * 50 + [4, 6, 9, 7, 5, 4, 2, 1] + [0.5] * 50
    triggers = run_detector(values)
    assert len(triggers) == 1
    assert triggers[0].peak_ts == 52 and triggers[0].peak_value == 9


def test_detector_ignores_stream_start_and_respects_cooldown():
    assert run_detector([9] * 5 + [0.5] * 30) == []
    values = [0.5] * 20 + [5, 6, 5, 1, 1] + [0.5] * 20 + [5, 6, 5, 1, 1] + [0.5] * 20
    assert len(run_detector(values)) == 1


def test_detector_bigger_moment_beats_cooldown():
    values = [0.5] * 20 + [5, 6, 5, 1, 1] + [0.5] * 20 + [9, 12, 9, 1, 1] + [0.5] * 20
    triggers = run_detector(values)
    assert [t.peak_value for t in triggers] == [6, 12]


def test_detector_pause():
    det = MomentDetector(3.0, min_session_age_s=0)
    det.paused = True
    assert all(det.on_tick(i, 10) is None for i in range(20))


def test_calibrate_threshold_rises_for_loud_channels():
    rng = np.random.default_rng(0)
    quiet = list(np.abs(rng.normal(0.5, 0.3, 3600)))
    loud = list(np.abs(rng.normal(3.0, 1.5, 3600)))
    assert calibrate_threshold(quiet, 3.0) == 3.0
    assert calibrate_threshold(loud, 3.0) > 5
    assert calibrate_threshold([9.0] * 50, 3.0) == 3.0  # not enough data yet


# ---- window ----

def words_from(spec: list[tuple[str, float, float]]) -> list[Word]:
    return [Word(w, s, e) for w, s, e in spec]


def test_sentence_starts_on_pause_and_punctuation():
    words = words_from([("Hello", 0, 0.4), ("there.", 0.5, 0.9), ("Now", 1.0, 1.2), ("go", 3.0, 3.2)])
    assert sentence_starts(words) == [0, 1.0, 3.0]


def test_refine_window_snaps_to_words_and_limits():
    words = [Word(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(84)]
    words[20] = Word("setup.", 10.0, 10.4)
    start, end, reason = refine_window(30.0, 42.0, words, min_len=12, max_len=45, target_len=25)
    assert 31.5 <= end <= 34.5
    assert 12 <= end - start <= 45
    assert start <= 26.0
    assert "end on word" in reason


def test_refine_window_without_speech_and_at_edges():
    start, end, _ = refine_window(30.0, 42.0, [], min_len=12, max_len=45, target_len=25)
    assert end == 32.5 and start == pytest.approx(10.0)
    start, end, _ = refine_window(2.0, 20.0, [], min_len=12, max_len=45, target_len=25)
    assert start == 0.0 and end - start >= 12


# ---- quality ----

def test_quality_flags_static_and_letterbox():
    static = np.full((20, 90, 160), 80, dtype=np.uint8)
    assert "static_or_black" in check_quality(static, [], 0, 20)
    rng = np.random.default_rng(0)
    moving = rng.integers(40, 200, (20, 90, 160)).astype(np.uint8)
    speech = [Word("hi", i, i + 0.9) for i in range(20)]
    assert check_quality(moving, speech, 0, 20) == []
    moving[:, :9, :] = 0
    moving[:, -9:, :] = 0
    assert "letterbox" in check_quality(moving, speech, 0, 20)


# ---- captions ----

def test_ass_helpers():
    assert ass_time(75.5) == "0:01:15.50"
    assert ass_color("#FFE600") == "&H00E6FF&"


def test_chunk_words_limits_and_breaks():
    words = [Word(w, i * 0.3, i * 0.3 + 0.25) for i, w in enumerate("oh my god bro what is that thing".split())]
    chunks = chunk_words(words)
    assert all(len(c) <= 4 for c in chunks)
    assert all(sum(len(w.w) for w in c) + len(c) - 1 <= 18 for c in chunks)
    paused = [Word("wait", 0, 0.3), Word("what", 1.0, 1.3)]
    assert len(chunk_words(paused)) == 2


def test_glossary_merges_words():
    words = [Word("kai", 0, 0.2), Word("sinat", 0.2, 0.5), Word("wins", 0.6, 0.9)]
    fixed = apply_glossary(words, {"kai sinat": "Kai Cenat"})
    assert [w.w for w in fixed] == ["Kai Cenat", "wins"]
    assert fixed[0].end == 0.5


def test_build_ass_highlights_each_word_and_adds_hook():
    words = [Word("no", 10.0, 10.3), Word("way", 10.3, 10.6), Word("bro", 10.6, 11.0)]
    ass = build_ass(words, clip_start=9.0, clip_end=20.0, layout="GAMEPLAY_BLUR", hook_text="wait for it")
    lines = [l for l in ass.splitlines() if l.startswith("Dialogue")]
    assert sum("Hook" in l for l in lines) == 1 and "WAIT FOR IT" in ass
    caption_lines = [l for l in lines if ",Cap," in l]
    assert len(caption_lines) == 3
    assert caption_lines[0].startswith("Dialogue: 1,0:00:01.00,0:00:01.30")
    assert "{\\c&H00E6FF&}NO{\\c&HFFFFFF&} WAY BRO" in caption_lines[0]


def test_build_ass_drops_words_outside_clip():
    words = [Word("early", 1.0, 1.5), Word("inside", 10.0, 10.5)]
    ass = build_ass(words, clip_start=9.0, clip_end=20.0, layout="FULLCAM")
    assert "INSIDE" in ass and "EARLY" not in ass


# ---- rank ----

def ctx() -> RankContext:
    return RankContext("Kai Cenat", "twitch", 1, "Grand Theft Auto VI", "GTA 6 DAY 1", 30, 7.5, 6, 5, 2,
                       8, 33, [], [], [])


def test_parse_rank_json_tolerates_fences_and_clamps():
    text = '```json\n{"score": 88, "title": "Kai Cenat loses it in GTA 6", "start_adjust_s": -20, ' \
           '"hook_text": "one two three four five six seven eight nine", "hashtags": ["#gta6"]}\n```'
    result = parse_rank_json(text)
    assert result.score == 88 and result.start_adjust_s == -6
    assert len(result.hook_text.split()) == 7


def test_parse_rank_json_rejects_garbage():
    with pytest.raises(Exception):
        parse_rank_json("sorry, I cannot help")
    with pytest.raises(Exception):
        parse_rank_json('{"score": 400, "title": "x"}')


def test_no_ai_means_no_verdict_even_for_very_strong_signals():
    """Signal strength alone never passes a moment (it used to score 75 against a minimum of 72)."""
    import asyncio
    from types import SimpleNamespace
    from clipforge.pipeline.rank import NotJudged, rank
    strong = ctx()
    strong.hype_peak, strong.strong = 99, True
    with pytest.raises(NotJudged):
        asyncio.run(rank(strong, SimpleNamespace(env={}), None))


# ---- layout ----

def test_classify_faces():
    # Stage 4: faces come per frame, and a webcam also needs its straight border.
    rng = np.random.default_rng(1)
    blocks = np.repeat(np.repeat(rng.integers(0, 256, (16, 11, 18), dtype=np.uint8), 40, axis=1), 40, axis=2)
    video = np.array([b[7 * i % 40:, 11 * i % 40:][:360, :640] for i, b in enumerate(blocks)])       # nothing stays put
    webcam = video.copy()
    webcam[:, 216:, 448:] = rng.integers(60, 70, (16, 144, 192), dtype=np.uint8)
    corner = [[(0.80 + 0.005 * (i % 3), 0.70, 0.06, 0.10)] for i in range(12)]
    result = classify_faces(corner + [[]] * 4, webcam)
    assert result.kind == "box" and result.box[0] + result.box[2] <= 1.0
    big = [[(0.40, 0.25, 0.22, 0.38)]] * 12
    assert classify_faces(big + [[]] * 4, video).kind == "fullcam"
    assert classify_faces(corner[:2] + [[]] * 14, webcam).kind == "none"


def test_layout_choice_and_filters():
    box = FaceResult("box", box=(0.75, 0.6, 0.22, 0.35))
    assert choose_layout(box) == "FACECAM_SPLIT"
    assert choose_layout(FaceResult("none")) == "GAMEPLAY_BLUR"
    split = video_filter("FACECAM_SPLIT", 1920, 1080, box, "c.ass")
    assert "vstack" in split and split.endswith("subtitles=c.ass[v]")
    assert "boxblur" in video_filter("GAMEPLAY_BLUR", 1920, 1080, FaceResult("none"), None)
    assert "crop=606:1080" in video_filter("FULLCAM", 1920, 1080, FaceResult("fullcam", face_cx=0.5), None)


# ---- slots ----

def st(name, viewers=1000, priority=3, discovered=True, score=0.0, platform="twitch") -> LiveStatus:
    return LiveStatus(name, platform, name.lower(), True, viewers=viewers, priority=priority,
                      discovered=discovered, score=score)


def test_pick_slots_priority_first_then_best_discovered():
    priority = [st("Kai", priority=1, discovered=False), st("Ninja", priority=2, discovered=False)]
    found = [st("a", score=3), st("b", score=5), st("c", score=4), st("kai", score=9)]
    chosen = pick_slots(priority, found, {}, max_channels=4, max_discovered=6, min_hold_s=1200, now=0)
    assert [c.streamer for c in chosen] == ["Kai", "Ninja", "b", "c"]


def test_pick_slots_one_platform_per_streamer():
    priority = [st("xQc", priority=1, discovered=False, platform="kick"),
                st("xQc", priority=1, discovered=False, platform="twitch")]
    assert len(pick_slots(priority, [], {}, max_channels=8, max_discovered=6, min_hold_s=0, now=0)) == 1


def test_pick_slots_holds_current_unless_much_better():
    current = {"twitch:a": 0.0}
    found = [st("a", score=3.0), st("b", score=4.0)]
    kept = pick_slots([], found, current, max_channels=1, max_discovered=1, min_hold_s=1200, now=60)
    assert kept[0].streamer == "a"
    found = [st("a", score=3.0), st("b", score=5.0)]
    swapped = pick_slots([], found, current, max_channels=1, max_discovered=1, min_hold_s=1200, now=60)
    assert swapped[0].streamer == "b"


# ---- chat parsing ----

def test_parse_twitch_line():
    line = "@badge-info=;tmi-sent-ts=1700000000000;color=#FF0000 :viewer1!viewer1@viewer1.tmi.twitch.tv PRIVMSG #kaicenat :NO WAY KEKW"
    ts, user, text = parse_twitch_line(line)
    assert ts == 1700000000.0 and user == "viewer1" and text == "NO WAY KEKW"
    assert parse_twitch_line("PING :tmi.twitch.tv") is None
    assert parse_twitch_line(":tmi.twitch.tv 001 justinfan123 :Welcome, GLHF!") is None


# ---- what counts as a real reaction ----

@pytest.mark.parametrize("text", ["LMAOOO", "KEKW", "lacyLUL", "OMEGALUL", "NO WAY", "??????", "bro what",
                                  "HAHAHAHA", "CLIP IT", "nah 😭", "WWWWW"])
def test_reactions_are_recognized(text):
    from clipforge.detect.signals import is_reaction
    assert is_reaction(normalize_chat(text))


@pytest.mark.parametrize("text", ["hello from brazil", "what game is next", "gifted 5 subs LETS GO W",
                                  "lacyRaid lacyRaid", "play fortnite", "good morning everyone"])
def test_ordinary_chat_and_channel_business_are_not_reactions(text):
    from clipforge.detect.signals import is_reaction
    assert not is_reaction(normalize_chat(text))


def test_chat_ignores_bots_commands_and_sub_spam():
    chat = ChatSignal(TOKENS)
    chat.add(5.0, "!discord", "viewer")
    chat.add(5.0, "Follow the socials!", "Nightbot")
    chat.add(5.0, "viewer99 subscribed with Prime", "viewer99")
    assert chat.raw(5) == 0.0
    chat.add(5.0, "LMAO", "viewer")
    assert chat.count[5] == 1


def test_reaction_share_separates_a_moment_from_a_raid():
    moment, raid = ChatSignal(TOKENS), ChatSignal(TOKENS)
    for i in range(30):
        moment.add(10 + i * 0.1, "LMAOOO" if i % 3 else "what is he doing", f"u{i}")
        raid.add(10 + i * 0.1, "hello from the stream next door", f"u{i}")
    assert moment.reaction_share(12) > 0.5
    assert raid.reaction_share(12) == 0.0
    assert ChatSignal(TOKENS).reaction_share(12) == 0.0   # too few messages to judge


def test_chat_timeline_lines_up_with_the_transcript():
    chat = ChatSignal(TOKENS)
    chat.add(1005.2, "NO WAY", "a")
    chat.add(1011.0, "LMAO", "b")
    assert chat.timeline(1000, 1020, origin=1000) == ["[5] NO WAY", "[11] LMAO"]


# ---- the editor's cut ----

def test_snap_to_words_keeps_whole_words():
    from clipforge.pipeline.process import snap_to_words
    words = [Word(f"w{i}", i * 1.0, i * 1.0 + 0.6) for i in range(50)]
    start, end = snap_to_words(10.3, 30.2, words, 57.0, 8, 55)
    assert start == pytest.approx(9.88) and end == pytest.approx(30.95)


def test_snap_to_words_rejects_nonsense_and_enforces_limits():
    from clipforge.pipeline.process import snap_to_words
    assert snap_to_words(None, 20, [], 57, 8, 55) is None
    assert snap_to_words(30, 31, [], 57, 8, 55) is None          # under 4 seconds: not a usable cut
    start, end = snap_to_words(20, 25, [], 57, 8, 55)             # short cut is widened to the minimum
    assert end - start == pytest.approx(8) and end <= 27
    start, end = snap_to_words(0, 57, [], 57, 8, 55)
    assert end - start == 55 and end == 57                        # too long: keeps the payoff end
    start, end = snap_to_words(50, 70, [], 57, 8, 55)             # end past the footage is clamped
    assert end == 57


def test_rank_reply_with_skip_verdict_and_no_packaging_parses():
    result = parse_rank_json('{"what_happens": "He reads donations.", "verdict": "skip", "score": 20, "reason": "nothing happens"}')
    assert result.verdict == "skip" and result.title == "" and result.start_s is None


def test_prompt_puts_taste_and_timelines_in_the_user_message():
    from clipforge.pipeline.rank import Example, system_prompt, user_prompt
    c = ctx()
    c.snapshot_dur = 57.0
    c.words = [Word("bro", 12.4, 12.6)]
    c.chat_sample = ["[13] LMAO"]
    c.taste = [Example(True, "fail", "He falls off the roof."),
               Example(False, "other", "He reads chat.", "boring, nothing happens")]
    text = user_prompt(c, {"default": "funny moments"})
    assert "[12.4] bro" in text and "[13] LMAO" in text and "REJECTED (boring" in text and "57.0s" in text
    system = system_prompt({}, "x")
    assert "json" in system and "verdict" in system and "Kai Cenat" not in user_prompt(ctx(), {}).split("Streamer:")[0]
