"""Tests for the engagement rework: evidence, viewer clips, live speech cues,
the editor's frames, the edit plan (jump cuts, cold open, zoom) and the
worker's timeouts and drop accounting."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import time

import pytest

from clipforge import config as config_module
from clipforge.live_transcript import LiveTranscriber, RollingTranscript
from clipforge.pipeline.transcribe import Word
from clipforge.render.edit import Piece, find_cuts, map_words, output_duration, plan_edit

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture()
def sup(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "ROOT", tmp_path)
    config_module.get_config.cache_clear()
    cfg = config_module.get_config()
    cfg.settings.render.encoder = "libx264"
    cfg.settings.render.caption_font = "DejaVu Sans"
    for key in ("DISCORD_BOT_TOKEN", "TWITCH_CLIENT_ID", "DEEPSEEK_API_KEY"):
        cfg.env.pop(key, None)
    from clipforge import youtube
    from clipforge.supervisor import Supervisor

    monkeypatch.setattr(youtube, "TOKEN", tmp_path / "missing.token.json")
    yield Supervisor(cfg)
    config_module.get_config.cache_clear()


def make_session(sup, now=None):
    from clipforge.session import ChannelSession
    from clipforge.watch import LiveStatus

    async def noop(job):
        pass

    s = ChannelSession(LiveStatus("Lacy", "twitch", "lacy", True, url="x", user_id="123"), sup.cfg, sup.db, noop)
    if now is not None:
        s.started = now - 3600
    return s


def say(transcript: RollingTranscript, wall: float, text: str, gap: float = 0.3) -> None:
    words = [Word(w, i * gap, i * gap + 0.25) for i, w in enumerate(text.split())]
    transcript.add(wall, words)


# ---- speech cues -----------------------------------------------------------

def test_cues_find_requests_and_reactions_but_not_bro_mid_sentence():
    t = RollingTranscript()
    say(t, 100, "okay so we go left here")
    say(t, 110, "NO WAY! bro what was that")
    say(t, 120, "Chat, clip that!")
    say(t, 130, "bro I was telling him about the car")      # "bro" mid-sentence: not a reaction
    cues = t.find_cues(0, 200)
    phrases = {(c.kind, c.phrase) for c in cues}
    assert ("reaction", "no way") in phrases and ("reaction", "what was that") in phrases
    assert ("clip_request", "clip that") in phrases
    assert not any(c.phrase == "bro" and c.ts >= 130 for c in cues)
    lines = t.lines(90, 125, origin=105)
    assert lines[0].startswith("[-5s] okay so") and "[+15s] Chat, clip that!" in lines


def test_bro_alone_counts():
    t = RollingTranscript()
    t.add(100, [Word("Bro.", 0, 0.3)])
    t.add(103, [Word("anyway", 0, 0.3)])
    assert [c.phrase for c in t.find_cues(0, 200)] == ["bro"]


def test_live_transcriber_drops_old_backlog(tmp_path):
    async def go():
        lt = LiveTranscriber()

        async def never():   # keep the worker from running in this test
            await asyncio.sleep(3600)
        lt._task = asyncio.create_task(never())
        for i in range(5):
            lt.submit("twitch:a", tmp_path / f"{i}.ts", i * 10.0, lambda *_: None)
        lt.submit("twitch:b", tmp_path / "b.ts", 0.0, lambda *_: None)
        lt._task.cancel()
        return lt
    lt = asyncio.run(go())
    assert [j.path.name for j in lt.queue if j.key == "twitch:a"] == ["3.ts", "4.ts"]
    assert lt.dropped == 3 and any(j.key == "twitch:b" for j in lt.queue)


# ---- evidence ----------------------------------------------------------------

def test_fast_chat_alone_is_not_evidence(sup):
    s = make_session(sup)
    s.chat_messages = 100
    for i in range(40):
        s.engine.add_chat(1000 + i * 0.1, "hello everyone", f"u{i}")
    s.engine.z_scores = lambda sec: (8.0, 0.2, 0.0)        # chat flying, nothing else
    ev = s.evidence(1002, now=1030)
    assert ev["passed"] is False and ev["kinds"] == []


def test_laughing_chat_needs_a_second_signal(sup):
    s = make_session(sup)
    s.chat_messages = 100
    for i in range(40):
        s.engine.add_chat(2000 + i * 0.1, "LMAOOO", f"u{i}")
    s.engine.z_scores = lambda sec: (8.0, 0.2, 0.0)
    assert s.evidence(2002, now=2030)["kinds"] == ["chat"]
    assert s.evidence(2002, now=2030)["passed"] is False
    say(s.transcript, 2001, "no way no way")
    ev = s.evidence(2002, now=2030)
    assert ev["passed"] is True and set(ev["kinds"]) == {"chat", "speech"}
    assert any('"no way"' in line for line in ev["lines"])


def test_clip_that_passes_alone(sup):
    s = make_session(sup)
    s.engine.z_scores = lambda sec: (0.0, 0.0, 0.0)
    say(s.transcript, 1005, "yo clip that")
    ev = s.evidence(1000, now=1030)
    assert ev["passed"] and ev["strong"] and ev["kinds"] == ["clip_request"]


def test_voice_and_motion_together_pass(sup):
    s = make_session(sup)
    s.engine.z_scores = lambda sec: (0.0, 3.1, 5.0) if sec == 1001 else (0.0, 0.0, 0.0)
    ev = s.evidence(1000, now=1030)
    assert ev["passed"] and set(ev["kinds"]) == {"voice", "motion"}


def test_viewer_clips_are_judged_against_the_streams_usual_rate(sup):
    now = 10_000.0
    s = make_session(sup, now=now)
    s.engine.z_scores = lambda sec: (0.0, 0.0, 0.0)

    def clip(cid, ts, title="omg"):
        return {"id": cid, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)), "title": title}

    s.add_viewer_clips([clip("a", now - 40), clip("b", now - 30, "he crashed lol")], now)
    ev = s.evidence(now - 50, now=now)
    assert ev["passed"] and ev["strong"] and "he crashed lol" in ev["viewer_titles"]

    # A busy stream where viewers clip all the time: 2 clips is just normal.
    busy = make_session(sup, now=now)
    busy.engine.z_scores = lambda sec: (0.0, 0.0, 0.0)
    busy.add_viewer_clips([clip(f"x{i}", now - 1100 + i * 30) for i in range(33)], now)   # ~3 per 90s
    busy.add_viewer_clips([clip("p", now - 40), clip("q", now - 35)], now)
    assert busy.viewer_baseline(now) > 2.5
    assert busy.evidence(now - 50, now=now)["passed"] is False
    busy.add_viewer_clips([clip(f"y{i}", now - 38 + i) for i in range(9)], now)
    assert busy.evidence(now - 50, now=now)["strong"] is True


def test_viewer_clip_cluster_starts_its_own_candidate(sup):
    async def go():
        now = time.time()
        s = make_session(sup, now=now)
        s.cfg.settings.signals.evidence_wait_s = 0
        s.engine.z_scores = lambda sec: (0.0, 0.0, 0.0)
        handled = []

        async def fake_handle(trigger, force=False, evidence=None):
            handled.append((trigger, evidence))
        s._handle_trigger = fake_handle
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 20))
        s.add_viewer_clips([{"id": "a", "created_at": ts, "title": "LOL"},
                            {"id": "b", "created_at": ts, "title": "bro fell"}], now)
        s._check_viewer_clusters()
        await asyncio.gather(*s._jobs)
        s._check_viewer_clusters()          # same clips again: no second candidate
        await asyncio.gather(*s._jobs)
        return s, handled
    s, handled = asyncio.run(go())
    assert len(handled) == 1
    trigger, ev = handled[0]
    assert trigger.reason == "viewer_clips" and ev["strong"]
    assert s.stats["viewer_clip_triggers"] == 1 and s.stats["candidates"] == 1


def test_same_moment_is_not_clipped_twice(sup):
    from clipforge.detect import MomentTrigger

    async def go():
        s = make_session(sup)
        s.cfg.settings.signals.evidence_wait_s = 0
        s.engine.z_scores = lambda sec: (0.0, 4.0, 6.0)
        handled = []

        async def fake_handle(trigger, force=False, evidence=None):
            handled.append(trigger)
        s._handle_trigger = fake_handle
        await s._consider(MomentTrigger(995, 1000, 1005, 5.0))
        await s._consider(MomentTrigger(1015, 1020, 1025, 9.0))     # 20s later: same moment
        await s._consider(MomentTrigger(1195, 1200, 1205, 5.0))     # a new moment
        return s, handled
    s, handled = asyncio.run(go())
    assert [t.peak_ts for t in handled] == [1000, 1200]
    assert s.stats["same_moment"] == 1


# ---- edit plan -----------------------------------------------------------------

def words_with_gap():
    first = [Word(f"a{i}", 10 + i * 0.4, 10.3 + i * 0.4) for i in range(10)]     # 10.0 .. 13.9
    second = [Word(f"b{i}", 18 + i * 0.4, 18.3 + i * 0.4) for i in range(25)]   # 18.0 .. 27.9
    return first + second


def test_jump_cut_removes_quiet_gap_and_keeps_speech():
    words = words_with_gap()
    pieces = plan_edit(10, 28, words, [(14.0, 17.9)], payoff_s=None, cold_open=False, zoom=False)
    assert [(p.src_a, p.src_b) for p in pieces] == [(10, 14.15), (17.75, 28)]
    assert output_duration(pieces) == pytest.approx(14.4, abs=0.01)


def test_loud_gap_is_not_cut():
    """No words but loud audio (a scream, an explosion) stays in."""
    assert find_cuts(10, 28, words_with_gap(), [], min_pause=0.6) == []


def test_cuts_respect_payoff_budget_and_min_len():
    words = words_with_gap()
    assert len(plan_edit(10, 28, words, [(14.0, 17.9)], payoff_s=15.0, cold_open=False, zoom=False)) == 1
    short = plan_edit(10, 19, words, [(14.0, 17.9)], payoff_s=None, cold_open=False, zoom=False, min_len=8)
    assert len(short) == 1                                   # cutting would leave under 8s
    tight = plan_edit(10, 28, words, [(14.0, 17.9)], payoff_s=None, cold_open=False, zoom=False,
                      max_removed_share=0.1)
    assert len(tight) == 1                                   # gap is bigger than 10% of the clip


def test_cold_open_and_zoom():
    words = words_with_gap()
    pieces = plan_edit(10, 28, words, [(14.0, 17.9)], payoff_s=22.0)
    assert pieces[0] == Piece(21.7, 23.5, 1.1, "cold")
    zoomed = [p for p in pieces if p.zoom > 1.11]
    assert len(zoomed) == 1 and zoomed[0].src_a == pytest.approx(21.85) and zoomed[0].src_b == pytest.approx(23.2)
    main = [p for p in pieces if p.source == "main"]
    assert main[0].src_a == 10 and main[-1].src_b == 28
    # Payoff right at the start: a cold open would just repeat it.
    assert all(p.source == "main" for p in plan_edit(10, 28, words, [], payoff_s=12.0))


def test_map_words_follows_the_edit():
    words = words_with_gap()
    pieces = plan_edit(10, 28, words, [(14.0, 17.9)], payoff_s=22.0)
    mapped = map_words(words, pieces)
    cold_len = pieces[0].length
    # The cold open shows the payoff words first, then the clip from its start.
    assert mapped[0].w == "b9" and mapped[0].start == pytest.approx(0.0, abs=0.06)
    first_main = next(w for w in mapped if w.w == "a0")
    assert first_main.start == pytest.approx(cold_len)
    b0 = next(w for w in mapped if w.w == "b0" and w.start > cold_len)
    assert b0.start == pytest.approx(cold_len + 4.15 + 0.25, abs=0.01)
    assert all(a.start <= b.start for a, b in zip(mapped, mapped[1:]))


# ---- the editor -----------------------------------------------------------------

def make_ctx(tmp_path, frames=True):
    from clipforge.pipeline.rank import RankContext
    stills = []
    if frames:
        for i in range(2):
            path = tmp_path / f"f{i}.jpg"
            path.write_bytes(b"\xff\xd8\xff fake jpeg")
            stills.append((i * 10.0, path))
    return RankContext(streamer="Lacy", platform="twitch", tier=1, category="Just Chatting", stream_title="t",
                       peak_offset_s=40, hype_peak=5, chat_z=3, audio_z=2, motion_z=0, start_s=20, end_s=50,
                       quality_flags=[], words=[Word("hi", 1, 1.2)], chat_sample=["[40.0] LOL"],
                       snapshot_dur=57, frames=stills, context_lines=["[-30s] we were talking about cars"],
                       viewer_titles=["he fell"], signals=['the streamer said "clip that"'], strong=True)


def test_prompt_carries_frames_context_and_evidence(tmp_path):
    from clipforge.pipeline.rank import user_content
    content = user_content(make_ctx(tmp_path), {"default": "funny"}, with_frames=True)
    assert isinstance(content, list) and content[0]["type"] == "text"
    text = content[0]["text"]
    assert "we were talking about cars" in text and "he fell" in text and 'said "clip that"' in text
    assert "2 still frames" in text
    assert [c["type"] for c in content[1:]] == ["text", "image_url", "text", "image_url"]
    assert content[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    plain = user_content(make_ctx(tmp_path), {"default": "funny"}, with_frames=False)
    assert isinstance(plain, str) and "still frames" not in plain


def test_vision_refusal_falls_back_to_text(sup, tmp_path, monkeypatch):
    from clipforge.pipeline import rank as rank_mod

    calls = []

    class Refuse(Exception):
        status_code = 400

    class FakeCompletions:
        async def create(self, **kw):
            content = kw["messages"][1]["content"]
            calls.append(type(content).__name__)
            if isinstance(content, list):
                raise Refuse("image input is not supported")

            class Msg:
                content = '{"what_happens": "x", "verdict": "post", "score": 80, "payoff_s": 41}'

            class Choice:
                message = Msg()
                finish_reason = "stop"

            class Reply:
                choices = [Choice()]
                usage = None
            return Reply()

    class FakeClient:
        chat = type("C", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(rank_mod, "_client", FakeClient())
    monkeypatch.setattr(rank_mod, "_model_checked", "deepseek-flash")
    monkeypatch.setattr(rank_mod, "_vision_ok", True)
    sup.cfg.env["DEEPSEEK_API_KEY"] = "test"
    result = asyncio.run(rank_mod.rank(make_ctx(tmp_path), sup.cfg, None))
    assert calls == ["list", "str"] and result.payoff_s == 41 and result.source == "llm"
    assert rank_mod._vision_ok is False


def test_frame_times_and_payoff_pick():
    from clipforge.pipeline.process import frame_times, pick_payoff
    times = frame_times(57, 45)
    assert len(times) == len(set(times)) and all(0 < t < 57 for t in times)
    assert all(abs(a - b) >= 1.0 for a, b in zip(times, times[1:]))
    assert pick_payoff(30.0, 45, 20, 50) == 30.0
    assert pick_payoff(55.0, 45, 20, 50) == 45          # editor's payoff outside the cut: use the peak
    assert pick_payoff(None, 60, 20, 50) is None


# ---- worker -----------------------------------------------------------------------

def test_stale_jobs_are_counted_not_silently_dropped(sup, tmp_path):
    from clipforge.pipeline.process import MomentJob

    async def go():
        job = MomentJob("Lacy", "twitch", "lacy", tmp_path / "x.mp4", 10,
                        moment_ts=time.time() - 30 * 60)
        await sup.submit(job)
        worker = asyncio.create_task(sup._worker())
        await asyncio.wait_for(sup.queue.join(), 5)
        worker.cancel()
    asyncio.run(go())
    assert sup.stats["dropped_stale"] == 1
    assert "dropped (stale) 1" in sup.pipeline_summary()


def test_slow_job_times_out(sup, tmp_path, monkeypatch):
    from clipforge import supervisor as sup_mod
    from clipforge.pipeline.process import MomentJob

    async def slow(*a, **k):
        await asyncio.sleep(10)
    monkeypatch.setattr(sup_mod, "process_moment", slow)
    sup.cfg.settings.pipeline.job_timeout_s = 0.2

    async def go():
        await sup.submit(MomentJob("Lacy", "twitch", "lacy", tmp_path / "x.mp4", 10))
        worker = asyncio.create_task(sup._worker())
        await asyncio.wait_for(sup.queue.join(), 5)
        worker.cancel()
    asyncio.run(go())
    assert sup.stats["timed_out"] == 1 and sup.busy == 0


# ---- ffmpeg ----------------------------------------------------------------------

def make_source(path, seconds=12, gop=60):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=640x360:rate=30:duration={seconds}", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={seconds}", "-af", "volume='if(between(t,4,6),0,1)':eval=frame",
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", str(gop), "-c:a", "aac",
                    "-f", "mpegts", str(path)], check=True)
    return path


@needs_ffmpeg
def test_keyframe_motion_and_quiet_detection(tmp_path):
    from clipforge.util import ffmpeg as ff
    src = make_source(tmp_path / "s.ts")
    motion = ff.motion_per_second(src, duration=12)
    assert len(motion) == 12 and motion.max() > 0
    quiet = ff.quiet_intervals(src)
    assert any(a <= 4.3 and b >= 5.7 for a, b in quiet)


@needs_ffmpeg
def test_render_follows_the_edit_plan(sup, tmp_path):
    from clipforge.render.facecam import FaceResult
    from clipforge.render.render import render_clip
    from clipforge.util import ffmpeg as ff
    src = make_source(tmp_path / "s.ts")
    cfg = sup.cfg.settings.render
    cfg.width, cfg.height = 360, 640
    plan = [Piece(7.0, 8.0, 1.1, "cold"), Piece(1.0, 4.0), Piece(6.0, 7.0), Piece(7.0, 8.0, 1.12),
            Piece(8.0, 10.0)]
    result = render_clip(src, 1, 10, layout="GAMEPLAY_BLUR", face=FaceResult("none"), ass_text=None,
                         out_path=tmp_path / "out" / "clip.mp4", cfg=cfg, plan=plan)
    info = ff.probe(result.path)
    assert info["duration"] == pytest.approx(output_duration(plan), abs=0.15)
    assert (info["width"], info["height"]) == (360, 640) and info["has_audio"]


def test_settings_yaml_wins_over_hardware_profile():
    from clipforge.config import Settings, apply_profile
    raw = {"hardware_profile": "gpu-8gb", "workers": {"max_concurrent_channels": 6}}
    w = apply_profile(Settings(**raw), raw).workers
    assert w.max_concurrent_channels == 6 and w.max_concurrent_nvenc == 2
    assert apply_profile(Settings(hardware_profile="gpu-24gb")).workers.max_concurrent_channels == 12
    assert apply_profile(Settings(hardware_profile="24gb")).workers.max_concurrent_channels == 12   # short alias


def test_profile_from_vram():
    from clipforge.config import profile_for_vram
    assert [profile_for_vram(mb) for mb in (4096, 8192, 16384, 24576)] == [
        "gpu-small", "gpu-8gb", "gpu-16gb", "gpu-24gb"]


# ---- framing ----------------------------------------------------------------------

def _moving(n=8, h=180, w=320, seed=0):
    rng = __import__("numpy").random.default_rng(seed)
    import numpy as np
    base = rng.integers(30, 220, size=(h, w)).astype(np.float32)
    return np.stack([np.roll(base, 7 * i, axis=1) for i in range(n)]).astype(np.uint8)


def _text_page(n=8, h=180, w=320):
    import numpy as np
    page = np.full((h, w), 235, np.uint8)
    for row in range(10, h - 10, 9):              # lines of "words"
        for col in range(6, w - 6, 14):
            page[row:row + 4, col:col + 9] = 30
    return np.stack([page] * n)


def test_content_box_finds_black_and_colored_bars():
    import numpy as np
    from clipforge.render.framing import FULL, content_box
    frames = _moving()
    frames[:, :, :40] = 0
    frames[:, :, 280:] = 0
    x, y, w, h = content_box(frames)
    assert (round(x, 3), round(w, 3), y, h) == (0.125, 0.75, 0.0, 1.0)
    gray = _moving()
    gray[:, :30, :] = 120                         # flat gray band on top
    assert content_box(gray)[1] == pytest.approx(30 / 180)
    assert content_box(_moving()) == FULL
    # A facecam parked in the right bar: the bar still goes when the cam is
    # shown on its own (facecam layouts), and stays otherwise.
    cam = _moving()
    cam[:, :, :40] = 0
    cam[:, :, 280:] = 0
    cam[:, 10:60, 285:315] = _moving(seed=3)[:, 10:60, 285:315]
    assert content_box(cam) == pytest.approx((0.125, 0.0, 0.875, 1.0))
    assert content_box(cam, ignore=(285 / 320, 10 / 180, 30 / 320, 50 / 180))[2] == pytest.approx(0.75, abs=0.01)
    # A dark scene that goes black for a moment is not a bar.
    dark = _moving()
    dark[:4, :, :60] = 0
    assert content_box(dark) == FULL
    # Mostly black (loading screen): leave it alone.
    black = np.zeros((6, 180, 320), np.uint8)
    black[:, 80:100, 150:170] = 200
    assert content_box(black) == FULL


def test_screen_share_needs_full_view_but_gameplay_does_not():
    from clipforge.render.framing import FULL, needs_full_view
    assert needs_full_view(_text_page(), FULL, "FACECAM_SPLIT") is True
    assert needs_full_view(_moving(), FULL, "FACECAM_SPLIT") is False
    assert needs_full_view(_text_page(), FULL, "GAMEPLAY_BLUR") is False     # already shows everything
    assert needs_full_view(_text_page(), FULL, "FULLCAM") is False


def test_full_view_layout_and_face_remap():
    from clipforge.render.facecam import FaceResult
    from clipforge.render.framing import remap_face
    from clipforge.render.render import choose_layout, video_filter
    cam = FaceResult("box", (0.7, 0.05, 0.2, 0.3))
    assert choose_layout(cam, full_view=True) == "FACECAM_FIT"
    assert choose_layout(FaceResult("fullcam", face_cx=0.5), full_view=True) == "GAMEPLAY_BLUR"
    assert choose_layout(cam) == "FACECAM_SPLIT"
    assert remap_face((0.7, 0.05, 0.2, 0.3), (0.125, 0.0, 0.75, 1.0)) == pytest.approx((0.7667, 0.05, 0.2333, 0.3), abs=1e-3)
    graph = video_filter("FACECAM_FIT", 1920, 1080, cam, None, content=(0.125, 0.0, 0.75, 1.0))
    assert "[raw]crop=1440:1080:240:0[scr]" in graph       # bars cut off the screen part...
    assert "[cam]crop=546:324:1262:54" in graph            # ...the cam is cut from the full frame
    assert "force_original_aspect_ratio=decrease" in graph        # the whole screen, not a slice


@needs_ffmpeg
def test_pillarboxed_screen_share_renders_whole_picture(sup, tmp_path):
    """A 4:3 picture inside black bars: the bars go, and the whole picture shows."""
    import numpy as np
    from clipforge.render.facecam import FaceResult
    from clipforge.render.framing import content_box
    from clipforge.render.render import render_clip
    from clipforge.util import ffmpeg as ff
    src = tmp_path / "boxed.ts"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=480x360:rate=30:duration=4", "-f", "lavfi", "-i", "sine=duration=4",
                    "-vf", "pad=640:360:80:0:black", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    "-f", "mpegts", str(src)], check=True)
    frames = ff.gray_frames(src, fps=2, size=(320, 180))
    box = content_box(frames)
    assert box[0] == pytest.approx(0.125, abs=0.01) and box[2] == pytest.approx(0.75, abs=0.02)
    cfg = sup.cfg.settings.render
    cfg.width, cfg.height = 360, 640
    out = render_clip(src, 0.5, 3.5, layout="GAMEPLAY_BLUR", face=FaceResult("none"), ass_text=None,
                      out_path=tmp_path / "o" / "clip.mp4", cfg=cfg, content=box).path
    frame = ff.gray_frames(out, start=1.0, duration=0.2, fps=5, size=(360, 640))[0].astype(np.float32)
    # The picture now fills the width: no black columns at the far left and right
    # of the band where it sits (the middle rows).
    band = frame[300:340]
    assert band[:, :6].mean() > 20 and band[:, -6:].mean() > 20
