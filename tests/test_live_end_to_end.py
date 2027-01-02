"""The running app, end to end: a stream served over local HTTP, recorded by the
real streamlink and ffmpeg, detected, judged by a fake AI, rendered, shown on the
dashboard and approved. Plus the bugs found by running it for real."""
import asyncio
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace as NS

import httpx
import numpy as np
import pytest

from clipforge.capture import recorder as capture
from clipforge.pipeline import rank as rank_mod
from clipforge.pipeline import transcribe as tr
from clipforge.supervisor import cleanup_disk
from clipforge.util import ffmpeg as ff
from clipforge.watch import LiveStatus
from test_evidence_and_edit import sup  # noqa: F401  (a fixture)

needs_tools = pytest.mark.skipif(not (ff.have("ffmpeg") and ff.have("streamlink")), reason="ffmpeg or streamlink missing")


# ---- programs installed next to Python -----------------------------------------------------

def test_streamlink_is_found_when_the_environment_is_not_activated(monkeypatch, tmp_path):
    name = "streamlink.exe" if os.name == "nt" else "streamlink"
    (tmp_path / "venv").mkdir()
    program = tmp_path / "venv" / name
    program.write_bytes(b"x")
    program.chmod(0o755)
    monkeypatch.setattr(ff.sys, "executable", str(tmp_path / "venv" / "python.exe"))
    monkeypatch.setenv("PATH", str(tmp_path))
    assert ff.have("streamlink") and os.path.samefile(ff.tool("streamlink"), program)
    started = []
    monkeypatch.setattr(capture.subprocess, "Popen",
                        lambda args, **kw: started.append(args[0]) or NS(stdout=NS(close=lambda: None), poll=lambda: 0))
    capture.Recorder("x", tmp_path / "out").start()
    assert os.path.samefile(started[0], program)
    assert not ff.have("no-such-program")


# ---- disk clean-up ----------------------------------------------------------------------

def fill(path, kb=600, age_s=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"0" * kb * 1000)
    os.utime(path, (time.time() - age_s,) * 2)
    return path


def test_archives_and_test_footage_never_cost_a_clip(sup):
    sup.cfg.settings.storage.max_total_gb = 0.001           # 1 MB
    clip = fill(sup.cfg.path("clips", "new.mp4"))
    others = [fill(sup.cfg.path(d, "old.mp4"), 3000, 90 * 86400) for d in ("archive", "testset", "tools")]
    cleanup_disk(sup.cfg, set())
    assert clip.exists() and all(o.exists() for o in others)


def test_over_the_limit_the_oldest_clips_go_first(sup):
    sup.cfg.settings.storage.max_total_gb = 0.001
    old, new = fill(sup.cfg.path("clips", "a.mp4"), age_s=5000), fill(sup.cfg.path("clips", "b.mp4"), age_s=10)
    cleanup_disk(sup.cfg, set())
    assert not old.exists() and new.exists()


def test_clean_up_spares_the_buffer_being_recorded(sup):
    live, dead = (sup.cfg.path("buffers", n) for n in ("live", "dead"))
    for folder in (live, dead):
        fill(folder / "r1.ts", 1)
        os.utime(folder, (time.time() - 3 * 3600,) * 2)
    cleanup_disk(sup.cfg, {str(live)})
    assert live.exists() and not dead.exists()


# ---- speech to text ---------------------------------------------------------------------

class Whisper:
    """Says "Look at that." every 3 seconds."""

    def __init__(self, broken=False):
        self.broken, self.asked = broken, []

    def transcribe(self, audio, word_timestamps=True, **_):
        self.asked.append(word_timestamps)

        def lines():
            for t in range(1, int(len(audio) / 16000) - 1, 3):
                if self.broken and word_timestamps and t > 1:
                    raise IndexError("boolean index did not match indexed array along axis 0; size of axis is 0 "
                                     "but size of corresponding boolean axis is 1")
                words = [NS(word=w, start=t + i * 0.3, end=t + i * 0.3 + 0.3, probability=0.9)
                         for i, w in enumerate(("Look", "at", "that."))]
                yield NS(text=" Look at that.", start=float(t), end=t + 0.9, words=words if word_timestamps else None)
        return lines(), NS(language="en")


@pytest.fixture
def whisper(monkeypatch):
    model = Whisper()
    monkeypatch.setattr(tr, "_load_model", lambda force_cpu=False: model)
    monkeypatch.setattr(tr, "_gpu_slots", threading.Semaphore(1))
    monkeypatch.setattr(tr, "_model_name", "fake")
    monkeypatch.setattr(tr, "_clip_waiting", 0)
    return model


def test_missing_word_times_fall_back_to_line_times(whisper):
    good = tr.transcribe_audio(np.zeros(16000 * 10, np.float32))
    whisper.broken = True
    whisper.asked.clear()
    t = tr.transcribe_audio(np.zeros(16000 * 10, np.float32))
    assert whisper.asked == [True, False] and t.text() == good.text() and t.words
    for a, b in zip(t.words, good.words):
        assert a.start == pytest.approx(b.start) and a.end == pytest.approx(b.end)
    assert tr.clip_jobs_waiting() == 0           # or live listening would wait forever


# ---- the whole app -----------------------------------------------------------------------

BURST = 32


@pytest.fixture(scope="module")
def stream_url(tmp_path_factory):
    """A 75 s stream on repeat, quiet but for a loud, busy burst, sent at normal speed like a real one."""
    video = tmp_path_factory.mktemp("live") / "stream.ts"
    burst = f"between(t,{BURST},{BURST + 5})"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=75",
                    "-f", "lavfi", "-i", "anoisesrc=color=pink:duration=75:sample_rate=48000",
                    "-filter_complex", f"[0:v]noise=alls=60:allf=t:enable='{burst}',format=yuv420p[v];"
                                       f"[1:a]volume='if({burst},1.0,0.01)':eval=frame[a]",
                    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast", "-g", "30",
                    "-c:a", "aac", str(video)], check=True)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "video/mp2t")
            self.end_headers()
            feed = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-re", "-stream_loop", "-1", "-i", str(video), "-c", "copy",
                                     "-f", "mpegts", "pipe:1"], stdout=subprocess.PIPE)
            try:
                shutil.copyfileobj(feed.stdout, self.wfile, 16384)
            except OSError:
                pass                # the recorder hung up
            finally:
                feed.kill()
                feed.wait()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"httpstream://http://127.0.0.1:{server.server_port}/live.ts"
    server.shutdown()


class FakeAI:
    def __init__(self):
        self.asked = []

    async def create(self, **kw):
        judge = "head editor of" in kw["messages"][0]["content"]
        self.asked.append("judge" if judge else "triage")
        reply = {"what_happens": "The screen explodes with noise.", "kind": "other", "hook": 8, "payoff": 8,
                 "standalone": 8, "keep": True, "payoff_s": 19.0, "reason": "It is loud.",
                 "quote": "Look at that", "quote_s": 19.0, "test_passed": True, "verdict": "post", "start_s": 7.0,
                 "end_s": 22.5, "title": "Tester Breaks The Screen", "hook_text": "Watch the screen", "hashtags": ["#test"]}
        return NS(choices=[NS(message=NS(content=json.dumps(reply)), finish_reason="stop")], usage=None)


@needs_tools
def test_a_live_stream_becomes_an_approved_clip(sup, stream_url, whisper, monkeypatch, tmp_path):
    s = sup.cfg.settings
    s.buffer.segment_seconds = 5
    s.detection.min_session_age_s = 25
    s.signals.evidence_wait_s, s.clip.pre_roll_s, s.clip.post_roll_s = 12, 20, 5
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        s.publish.dashboard_port = free.getsockname()[1]
    ai = FakeAI()
    monkeypatch.setattr(rank_mod, "_client", NS(chat=NS(completions=ai)))
    monkeypatch.setattr(rank_mod, "_model_checked", "deepseek-flash")
    sup.cfg.env["DEEPSEEK_API_KEY"] = "test"

    async def live():
        return [LiveStatus("Tester", "test", "tester", True, title="A test", url=stream_url)]

    async def nobody():
        return []
    monkeypatch.setattr(sup.watcher, "priority_live", live)
    monkeypatch.setattr(sup.watcher, "discover", nobody)

    async def scenario():
        app = asyncio.create_task(sup.run())
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{s.publish.dashboard_port}") as web:
                end, status = time.time() + s.pipeline.job_timeout_s, {}     # a busy PC renders slowly
                while time.time() < end and not status.get("pending") and not app.done():
                    await asyncio.sleep(1)
                    try:
                        status = (await web.get("/api/status")).json()
                    except httpx.TransportError:
                        continue                    # still starting
                assert status.get("pending"), (sup.pipeline_summary(), sup.db.query("SELECT step, reason FROM candidates"))
                assert len(status["sessions"]) == 1
                clip = status["pending"][0]
                assert (await web.get(f"/preview/{clip['id']}")).status_code == 200
                assert (await web.post(f"/api/clips/{clip['id']}/approve")).status_code == 200
                await asyncio.gather(*sup._background)
                recorder = next(iter(sup.sessions.values())).recorder
                programs = [recorder._ffmpeg, recorder._streamlink]
                assert all(p.poll() is None for p in programs)
        finally:
            app.cancel()
            await asyncio.gather(app, return_exceptions=True)
        return clip["id"], programs

    clip_id, programs = asyncio.run(scenario())
    clip = sup.db.get("clips", clip_id)
    assert clip["approval_status"] == "approved" and clip["title"] == "Tester Breaks The Screen"
    info = ff.probe(clip["file_path"])
    assert (info["width"], info["height"]) == (s.render.width, s.render.height) and info["has_audio"]
    assert ai.asked[:2] == ["triage", "judge"]
    assert list((tmp_path / "data" / "outbox").glob("*/caption.txt"))
    assert {p["status"] for p in sup.db.query("SELECT status FROM posts")} == {"manual_pending"}     # nothing was posted
    # Stopping the app stops its programs and closes the session.
    assert all(p.poll() is not None for p in programs)
    assert [r["status"] for r in sup.db.query("SELECT status FROM sessions")] == ["ended"]
    assert sup.stats["failed"] == sup.stats["timed_out"] == 0
