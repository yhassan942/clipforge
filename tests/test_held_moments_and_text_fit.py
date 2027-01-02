"""Stage 0: the editor always sees frames, nothing renders unjudged, and
on-screen text is centered, inside the safe area and clear of the facecam."""
import asyncio
import re
import shutil
import subprocess
import time

import numpy as np
import pytest

from clipforge.pipeline import process as process_mod
from clipforge.pipeline import rank as rank_mod
from clipforge.pipeline.process import MomentJob
from clipforge.pipeline.transcribe import Transcript, Word
from clipforge.render.captions import build_ass
from clipforge.render.render import LAYOUTS, TOP_H
from test_evidence_and_edit import make_ctx, make_source, sup  # noqa: F401  (sup is a fixture)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
GOOD = '{"what_happens": "x", "verdict": "post", "score": 90, "title": "T", "framing": "full"}'


class ImageError(Exception):
    status_code = 400


@pytest.fixture
def api(sup, monkeypatch):
    """A fake DeepSeek. `api.replies` holds text or exceptions; the last one repeats."""
    from types import SimpleNamespace as NS

    class Api:
        replies = [GOOD]
        calls = []

        async def create(self, **kw):
            self.calls.append(type(kw["messages"][1]["content"]).__name__)
            reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            if isinstance(reply, Exception):
                raise reply
            return NS(choices=[NS(message=NS(content=reply), finish_reason="stop")], usage=None)

    fake = Api()
    fake.calls = []
    monkeypatch.setattr(rank_mod, "_client", NS(chat=NS(completions=fake)))
    monkeypatch.setattr(rank_mod, "_model_checked", "deepseek-flash")
    monkeypatch.setattr(rank_mod, "RETRY_DELAY_S", 0)
    sup.cfg.env["DEEPSEEK_API_KEY"] = "test"
    return fake


def ask(ctx, sup, db=None):
    return asyncio.run(rank_mod.rank(ctx, sup.cfg, db))


# ---- the editor -------------------------------------------------------------------

def test_one_image_error_is_retried_with_frames(sup, api, tmp_path):
    api.replies = [ImageError("bad image"), GOOD]
    assert ask(make_ctx(tmp_path), sup).source == "llm+frames"
    assert api.calls == ["list"] * 3            # the failed call, then triage and judge again


def test_image_errors_never_blind_later_calls(sup, api, tmp_path):
    api.replies = [ImageError("bad image")]
    with pytest.raises(rank_mod.NotJudged, match="bad image"):
        ask(make_ctx(tmp_path), sup)
    api.replies = [GOOD]
    assert ask(make_ctx(tmp_path), sup).source == "llm+frames"
    assert set(api.calls) == {"list"}


def test_missing_frames_are_not_judged_blind(sup, api, tmp_path):
    ctx = make_ctx(tmp_path)
    for _, path in ctx.frames:
        path.unlink()
    with pytest.raises(rank_mod.NotJudged):
        ask(ctx, sup)
    ctx.frames = []
    with pytest.raises(rank_mod.NotJudged):
        ask(ctx, sup)
    assert api.calls == []


def test_spent_budget_and_bad_json_are_not_a_verdict(sup, api, tmp_path):
    api.replies = ["not json"]
    with pytest.raises(rank_mod.NotJudged):
        ask(make_ctx(tmp_path), sup)
    api.calls.clear()
    sup.db.add_llm_usage(1, 1, sup.cfg.settings.rank.daily_cost_cap_usd)
    with pytest.raises(rank_mod.NotJudged, match="budget"):
        ask(make_ctx(tmp_path), sup, sup.db)
    assert api.calls == []


# ---- holding moments --------------------------------------------------------------

def run_worker(sup, job, until, timeout=5):
    async def go():
        await sup.submit(job)
        worker = asyncio.create_task(sup._worker())
        end = time.time() + timeout
        while not until() and time.time() < end:
            await asyncio.sleep(0.01)
        worker.cancel()
        for t in list(sup._background):
            t.cancel()
    asyncio.run(go())
    assert until(), dict(sup.stats)


def make_job(sup, tmp_path, **kw):
    mid = sup.db.insert("moments", status="queued")
    return MomentJob("Lacy", "twitch", "lacy", tmp_path / "x.mp4", 10, moment_id=mid, **kw)


@pytest.fixture
def alerts(sup, monkeypatch):
    sent = []

    async def notify(text):
        sent.append(text)

    async def post_clip(clip):
        pass
    monkeypatch.setattr(sup.bot, "notify", notify)
    monkeypatch.setattr(sup.bot, "post_clip", post_clip)
    sup.cfg.settings.pipeline.hold_retry_s = 0.02
    return sent


def test_unjudged_moment_is_held_then_judged_with_one_alert(sup, tmp_path, monkeypatch, alerts):
    from clipforge import supervisor as sup_mod
    tries = []

    async def process(job, cfg, db):
        tries.append(1)
        if len(tries) < 4:
            raise rank_mod.NotJudged("api down")
        return {"id": 1}
    monkeypatch.setattr(sup_mod, "process_moment", process)
    run_worker(sup, make_job(sup, tmp_path), lambda: sup.stats["rendered"] == 1)
    assert len(tries) == 4 and len(alerts) == 1 and "api down" in alerts[0]
    assert sup.stats["failed"] == 0


@pytest.mark.parametrize("force", [False, True])
def test_held_moment_expires_when_stale(sup, tmp_path, monkeypatch, alerts, force):
    from clipforge import supervisor as sup_mod

    async def process(job, cfg, db):
        raise rank_mod.NotJudged("api down")
    monkeypatch.setattr(sup_mod, "process_moment", process)
    age = sup.cfg.settings.pipeline.max_job_age_minutes * 60
    job = make_job(sup, tmp_path, moment_ts=time.time() - age + 0.3, force=force)
    run_worker(sup, job, lambda: sup.stats["dropped_unjudged"] + sup.stats["dropped_stale"] == 1)
    assert sup.db.get("moments", job.moment_id)["status"] == "expired"
    assert sup.queue.empty()


@needs_ffmpeg
@pytest.mark.parametrize("force", [False, True])
def test_ai_off_renders_nothing_and_transcribes_once(sup, tmp_path, monkeypatch, alerts, force):
    src = make_source(tmp_path / "x.mp4")
    heard, rendered = [], []
    monkeypatch.setattr(process_mod, "transcribe", lambda p: heard.append(1) or Transcript())
    monkeypatch.setattr(process_mod, "compose", lambda *a, **k: rendered.append(1))
    job = make_job(sup, tmp_path, hype_peak=99, strong=True, force=force)
    job.snapshot_path = src
    run_worker(sup, job, lambda: sup.stats["held"] >= 3, timeout=30)
    assert rendered == [] and len(heard) == 1 and sup.db.query("SELECT * FROM clips") == []


@needs_ffmpeg
def test_replay_with_ai_off_renders_nothing(sup, tmp_path, monkeypatch):
    from clipforge.old_videos import replay as replay_mod
    from clipforge.detect.detector import MomentTrigger
    from clipforge.watch import LiveStatus
    video = make_source(tmp_path / "v.mp4")
    monkeypatch.setattr(process_mod, "transcribe", lambda p: Transcript())
    rec = replay_mod.Recording("v", LiveStatus("S", "file", "v"), [replay_mod.SegmentSignals(0, 12, [], [], [])],
                               video=video)
    gate, _ = replay_mod.simulate(rec, sup.cfg)
    trigger = MomentTrigger(6, 6, 6, 99.0)
    decision = replay_mod.Decision(trigger, "passed", {}, gate.candidate_fields(trigger, "passed"),
                                   gate.make_job(trigger, video, 0, {}))
    monkeypatch.setattr(replay_mod, "load_video", lambda *a: rec)
    monkeypatch.setattr(replay_mod, "simulate", lambda *a, **k: (gate, [decision]))
    clips = asyncio.run(replay_mod.replay_file(video, sup.cfg, sup.db, streamer="S", force=True))
    assert clips == [] and sup.db.query("SELECT * FROM clips") == []
    assert [c["step"] for c in sup.db.query("SELECT * FROM candidates")] == ["unjudged"]


@needs_ffmpeg
def test_editor_full_view_choice_is_used(sup, api, tmp_path):
    from clipforge.render.facecam import FaceResult
    from clipforge.render.framing import plan_framing
    from clipforge.util import ffmpeg as ff
    result = ask(make_ctx(tmp_path), sup)
    frames = ff.gray_frames(make_source(tmp_path / "s.mp4"), duration=5, fps=2, size=(320, 180))
    webcam = FaceResult("box", box=(0.0, 0.0, 0.25, 0.3), face=(0.1, 0.1, 0.05, 0.1))
    framing = plan_framing(frames, webcam, editor=process_mod._editor_framing(result))
    assert (framing.full, framing.by) == (True, "editor")


# ---- on-screen text, measured in rendered pixels ------------------------------------

LONG_HOOK = "Screaming multimillionaire streamers absolutely demolished Wembley's MWWMWWMWWMWWMWWMWW"
LONG_CONTEXT = "Seventeen uninterrupted hours into the championship marathon without sleeping whatsoever"
LONG_WORDS = [Word("congratulationseverybody", 0.0, 1.0), Word("WWWWWWWWW", 1.0, 1.7),
              Word("MMMMMMMM", 1.7, 2.4), Word("absolutely", 2.6, 3.5), Word("unbelievable.", 3.5, 4.4),
              Word("WWWWWWWWW", 5.5, 6.0), Word("MMMMMMMM", 6.0, 6.5)]


def ink(ass, t, tmp_path, gray=(255, 0, 255)):
    """Bounding box (x0, y0, x1, y1) of everything drawn at time t."""
    (tmp_path / "t.ass").write_text(ass, encoding="utf-8")
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                          "color=c=0x00FF00:s=1080x1920:r=10:d=8", "-vf",
                          f"format=rgb24,subtitles=t.ass,trim=start={t},format=rgb24", "-frames:v", "1",
                          "-f", "rawvideo", "-"], cwd=tmp_path, check=True, capture_output=True).stdout
    img = np.frombuffer(raw, np.uint8).reshape(1920, 1080, 3).astype(int)
    drawn = np.abs(img - img[0, 0]).sum(axis=2) > 60
    ys, xs = np.where(drawn)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


@needs_ffmpeg
@pytest.mark.parametrize("layout", LAYOUTS)
def test_longest_text_fits_every_layout(layout, tmp_path):
    kw = dict(clip_start=0, clip_end=8, layout=layout, font="Arial Black")
    full = build_ass(LONG_WORDS, hook_text=LONG_HOOK, context_text=LONG_CONTEXT, **kw)

    def only(style):
        return "\n".join(l for l in full.splitlines() if not l.startswith("Dialogue") or f",{style}," in l) + "\n"
    boxes = {(style, t): ink(only(style), t, tmp_path)
             for style, times in (("Hook", [0.5]), ("Ctx", [3.5]), ("Cap", [0.5, 2.0, 3.8, 6.2])) for t in times}
    for key, box in boxes.items():
        assert box, key
        x0, y0, x1, y1 = box
        assert x1 - x0 <= 801 and abs((x0 + x1) / 2 - 540) <= 6, (key, box)
        assert y0 >= 250 and y1 <= 1570, (key, box)
        if layout.startswith("FACECAM"):
            assert y0 >= TOP_H, (key, box)
    assert boxes["Cap", 0.5][1] > boxes["Hook", 0.5][3] and boxes["Cap", 2.0][1] > boxes["Hook", 0.5][3]
    assert boxes["Cap", 3.8][1] > boxes["Ctx", 3.5][3]


@needs_ffmpeg
def test_text_fits_in_a_font_with_its_own_bold_file(tmp_path):
    """The styles are bold, so the bold file is drawn and has to be the one measured."""
    ass = build_ass([], clip_start=0, clip_end=8, layout="FULLCAM", hook_text=LONG_HOOK, font="Verdana")
    x0, _, x1, _ = ink(ass, 0.5, tmp_path)
    assert x1 - x0 <= 801


def test_text_uses_at_most_two_lines_and_short_hooks_keep_their_size():
    ass = build_ass([], clip_start=0, clip_end=8, layout="FULLCAM", hook_text=LONG_HOOK)
    hook = next(l for l in ass.splitlines() if ",Hook," in l)
    assert hook.count("\\N") == 1
    short = build_ass([], clip_start=0, clip_end=8, layout="FULLCAM", hook_text="wait for it")
    hook = next(l for l in short.splitlines() if ",Hook," in l)
    assert "\\N" not in hook and "\\pos(540," in hook
    assert int((re.search(r"\\fs(\d+)", hook) or [0, 58])[1]) == 58
