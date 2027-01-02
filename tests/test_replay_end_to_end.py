"""End-to-end test on a synthetic video: detection -> snapshot -> render.

Builds a 4-minute test video with two loud, high-motion bursts and matching
chat bursts, then checks the replay pipeline finds both and renders vertical
clips. Needs ffmpeg; skipped when it is missing. Runs on the CPU.
"""
import asyncio
import json
import shutil
import subprocess

import pytest

from clipforge import config as config_module
from clipforge.db import Database
from clipforge.pipeline.transcribe import Word
from clipforge.render.captions import build_ass
from clipforge.render.facecam import FaceResult
from clipforge.render.render import render_clip
from clipforge.util import ffmpeg as ff

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
BURSTS = (100, 205)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    out = tmp_path_factory.mktemp("vid") / "stream.mp4"
    quiet = "+".join(f"between(t,{b},{b + 5})" for b in BURSTS)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        # Slow-moving picture normally; fast noise during the bursts.
        "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=240",
        "-f", "lavfi", "-i", "anoisesrc=color=pink:duration=240:sample_rate=16000",
        "-filter_complex",
        f"[0:v]noise=alls=60:allf=t:enable='{quiet}',format=yuv420p[v];"
        f"[1:a]volume='if({quiet},1.0,0.01)':eval=frame[a]",
        "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast", "-g", "30",
        "-c:a", "aac", str(out)], check=True)
    return out


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "ROOT", tmp_path)
    config_module.get_config.cache_clear()
    cfg = config_module.get_config()
    cfg.settings.render.encoder = "libx264"
    cfg.settings.render.caption_font = "DejaVu Sans"
    cfg.env.pop("DEEPSEEK_API_KEY", None)
    yield cfg
    config_module.get_config.cache_clear()


def strict(cfg):
    s, d = cfg.settings.signals, cfg.settings.detection
    s.voice_z, s.motion_z = 2.5, 4.0
    d.cooldown_seconds, d.min_gap_seconds, d.min_session_age_s, d.max_triggers_per_hour = 90, 60, 120, 6


def write_chat(path):
    comments = [{"content_offset_seconds": t + 0.3, "message": {"body": f"hello {t}"}} for t in range(240)]
    for b in BURSTS:
        comments += [{"content_offset_seconds": b + 1 + i * 0.1, "message": {"body": "NO WAY"}} for i in range(50)]
    path.write_text(json.dumps({"comments": comments}))
    return path


def test_replay_finds_bursts_and_renders_vertical_clips(video, cfg, tmp_path, monkeypatch):
    from clipforge.pipeline import process as process_mod
    from clipforge.pipeline.rank import RankResult

    async def editor(ctx, cfg, db=None):       # nothing renders without a verdict, so stand in for the AI
        return RankResult(score=90, title=f"{ctx.streamer} clip")
    monkeypatch.setattr(process_mod, "rank", editor)
    from clipforge.old_videos.replay import find_moments, replay_file
    from clipforge.capture.chat import load_chat_file

    chat_file = write_chat(tmp_path / "chat.json")
    shipped = [t.peak_ts for t in find_moments(video, load_chat_file(chat_file), cfg)[0]]
    assert all(any(b - 2 <= p <= b + 8 for p in shipped) for b in BURSTS)
    # Written for the strict thresholds; the shipped ones are generous on purpose.
    strict(cfg)
    triggers, _ = find_moments(video, load_chat_file(chat_file), cfg)
    peaks = [t.peak_ts for t in triggers]
    assert len(peaks) == 2
    assert all(any(b - 2 <= p <= b + 8 for b in BURSTS) for p in peaks)

    db = Database(tmp_path / "test.db")
    clips = asyncio.run(replay_file(video, cfg, db, streamer="Test Streamer", chat_path=chat_file,
                                    top=5, category="Grand Theft Auto VI"))
    assert len(clips) == 2
    for clip in clips:
        info = ff.probe(clip["file_path"])
        assert (info["width"], info["height"]) == (1080, 1920)
        assert 8 <= info["duration"] <= 56 and info["has_audio"]
        assert clip["title"].startswith("Test Streamer") and clip["layout"] == "GAMEPLAY_BLUR"
        assert ff.probe(clip["preview_path"])["width"] == 720
        assert clip["approval_status"] == "pending" and clip["approved_by"] is None


@pytest.mark.parametrize("layout,face", [
    ("FACECAM_SPLIT", FaceResult("box", box=(0.72, 0.60, 0.25, 0.38))),
    ("FULLCAM", FaceResult("fullcam", face_cx=0.4)),
])
def test_other_layouts_render_with_captions(video, cfg, tmp_path, layout, face):
    words = [Word(w, 101 + i * 0.4, 101.35 + i * 0.4) for i, w in enumerate("oh my god no way bro".split())]
    ass = build_ass(words, clip_start=98, clip_end=112, layout=layout, hook_text="Wait for it",
                    font="DejaVu Sans")
    result = render_clip(video, 98, 112, layout=layout, face=face, ass_text=ass,
                         out_path=tmp_path / layout / "clip.mp4", cfg=cfg.settings.render)
    info = ff.probe(result.path)
    assert (info["width"], info["height"]) == (1080, 1920) and result.layout == layout
    assert 13 <= info["duration"] <= 15


def test_bundle_has_video_and_caption(video, cfg, tmp_path):
    from clipforge.posting.bundle import make_bundle

    clip_file = tmp_path / "c.mp4"
    ff.cut(video, clip_file, 100, 10)
    clip = {"id": 7, "title": "Test Streamer does a thing in GTA 6", "hashtags": ["#gta6", "#test"],
            "streamer": "Test Streamer", "handle": "test", "file_path": str(clip_file)}
    bundle = make_bundle(clip, cfg)
    assert bundle["video"].exists() and "#gta6" in (bundle["folder"] / "caption.txt").read_text()


def test_ring_buffer_segments_and_snapshot(video, tmp_path):
    """Segment a file the way the recorder does, then cut a snapshot across segments."""
    from clipforge.capture.recorder import Recorder, snapshot

    rec = Recorder("unused", tmp_path / "buf", segment_seconds=10, ring_segments=6)
    rec.out_dir.mkdir()
    rec._run = 1
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-t", "95", "-i", str(video),
                    "-c", "copy", "-f", "segment", "-segment_time", "10", "-reset_timestamps", "1",
                    "-segment_format", "mpegts", str(rec.out_dir / "r1_%05d.ts")], check=True)
    segments = rec.poll_new_segments()
    # The last file is treated as still being written, and the ring keeps only 6.
    assert len(segments) >= 8 and len(rec.ring.segments) == 6
    assert len(list(rec.out_dir.glob("*.ts"))) == 7
    ring = rec.ring.segments
    assert all(abs(a.wall_end - b.wall_start) < 0.01 for a, b in zip(ring, ring[1:]))

    t0 = ring[1].wall_start + 3
    result = snapshot(rec.ring, t0, t0 + 25, tmp_path / "snap.mp4")
    assert result is not None
    path, wall_start = result
    assert wall_start == ring[1].wall_start
    assert 28 <= ff.probe(path)["duration"] <= 42
    assert snapshot(rec.ring, 0, 1, tmp_path / "none.mp4") is None


def test_recorder_stall_is_judged_by_file_freshness(tmp_path):
    import os
    import time as _time
    from clipforge.capture.recorder import Recorder

    rec = Recorder("unused", tmp_path / "buf")
    rec.out_dir.mkdir()
    rec._run = 1
    rec.alive = lambda: True
    rec._started_at = _time.time() - 300
    rec._last_new_segment = _time.time() - 300      # this program has not polled for 5 minutes
    seg = rec.out_dir / "r1_00000.ts"
    seg.write_bytes(b"x")
    assert rec.stalled() is False                   # but the file is fresh: recording is healthy
    os.utime(seg, (_time.time() - 120, _time.time() - 120))
    assert rec.stalled() is True
    rec.alive = lambda: False
    assert rec.stalled() is True
