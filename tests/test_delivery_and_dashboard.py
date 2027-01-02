"""Phase 2 tests: long cuts, the dashboard API, approval and delivery,
the context card and YouTube metadata. No network needed."""
import asyncio
import shutil
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from clipforge import config as config_module
from clipforge.render.longcut import longcut_title, pick_clips
from clipforge.pipeline.rank import parse_rank_json
from clipforge.pipeline.transcribe import Word
from clipforge.render.captions import build_ass
from clipforge.util import ffmpeg as ff
from clipforge.posting.youtube import build_metadata

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def row(i, length, score, status="approved"):
    return {"id": i, "start_s": 0.0, "end_s": float(length), "score": score, "moment_ts": 1000 - i,
            "approval_status": status}


def test_pick_clips_reaches_a_minute_without_passing_ninety():
    clips = [row(1, 30, 90), row(2, 25, 80), row(3, 40, 70), row(4, 20, 60)]
    chosen = pick_clips(clips)
    total = sum(c["end_s"] for c in chosen)
    assert 61 <= total <= 90
    assert [c["id"] for c in chosen] == [4, 2, 1]          # 3 skipped (would pass 90), time order
    assert pick_clips([row(1, 30, 90), row(2, 20, 80)]) == []


def test_longcut_title():
    assert longcut_title("Kai Cenat", 3, "Grand Theft Auto VI") == "3 times Kai Cenat lost it in GTA 6"
    assert longcut_title("xQc", 4, "") == "4 times xQc lost it"


def test_context_card_follows_the_hook():
    words = [Word("hi", 10.0, 10.4)]
    ass = build_ass(words, clip_start=9, clip_end=25, layout="FULLCAM", hook_text="Wait",
                    context_text="14 hours into his marathon")
    ctx = [l for l in ass.splitlines() if ",Ctx," in l]
    assert len(ctx) == 1 and ctx[0].startswith("Dialogue: 2,0:00:02.60,0:00:04.80")
    assert ",Ctx," not in build_ass(words, clip_start=9, clip_end=25, layout="FULLCAM")


def test_rank_json_accepts_context_and_old_replies():
    with_ctx = parse_rank_json('{"score": 70, "title": "A", "context_text": "one two three four five six seven eight nine ten eleven"}')
    assert len(with_ctx.context_text.split()) == 10
    assert parse_rank_json('{"score": 70, "title": "A"}').context_text == ""


def test_youtube_metadata():
    clip = {"title": "T" * 150, "hashtags": ["#gta6", "#kaicenat"], "category": "Grand Theft Auto VI"}
    meta = build_metadata(clip, "caption", "public")
    assert len(meta["snippet"]["title"]) == 100 and meta["snippet"]["tags"] == ["gta6", "kaicenat"]
    assert meta["snippet"]["categoryId"] == "20" and meta["status"]["selfDeclaredMadeForKids"] is False
    assert build_metadata({"title": "x", "category": "IRL"}, "", "private")["snippet"]["categoryId"] == "24"


@pytest.fixture()
def sup(tmp_path, monkeypatch):
    """A supervisor on a temp folder with Discord and YouTube off."""
    monkeypatch.setattr(config_module, "ROOT", tmp_path)
    config_module.get_config.cache_clear()
    cfg = config_module.get_config()
    cfg.settings.render.encoder = "libx264"
    cfg.settings.render.caption_font = "DejaVu Sans"
    for key in ("DISCORD_BOT_TOKEN", "TWITCH_CLIENT_ID", "DEEPSEEK_API_KEY"):
        cfg.env.pop(key, None)
    from clipforge.posting import youtube
    from clipforge.supervisor import Supervisor

    monkeypatch.setattr(youtube, "TOKEN", tmp_path / "missing.token.json")
    yield Supervisor(cfg)
    config_module.get_config.cache_clear()


def make_clip_file(path, seconds=8, fps=30):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=270x480:rate={fps}:duration={seconds}", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={seconds}", "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac", str(path)], check=True)
    return path


def add_clip(sup, tmp_path, name, seconds=8, score=80, status="pending", fps=30):
    f = make_clip_file(tmp_path / "src" / f"{name}.mp4", seconds, fps)
    return sup.db.insert("clips", streamer="Kai Cenat", platform="twitch", handle="kaicenat",
                         category="Grand Theft Auto VI", start_s=0.0, end_s=float(seconds), layout="FULLCAM",
                         file_path=str(f), preview_path=str(f), score=score, title=f"Kai Cenat clip {name}",
                         hashtags_json=["#gta6", "#kaicenat"], quality_flags_json=[], approval_status=status,
                         moment_ts=time.time(), timings_json={"total_since_moment": 95.0})


@needs_ffmpeg
def test_approve_once_then_bundle_and_manual_posts(sup, tmp_path):
    clip_id = add_clip(sup, tmp_path, "a")

    async def run():
        assert await sup.approve_clip(clip_id, "tester") is True
        assert await sup.approve_clip(clip_id, "tester") is False      # second tap does nothing
        assert await sup.reject_clip(clip_id) is False
        await asyncio.gather(*sup._background)

    asyncio.run(run())
    clip = sup.db.get("clips", clip_id)
    assert clip["approval_status"] == "approved" and clip["approved_by"] == "tester"
    posts = sup.db.query("SELECT platform, status FROM posts WHERE clip_id = ?", (clip_id,))
    assert {p["platform"] for p in posts} == {"youtube", "tiktok", "instagram", "facebook", "x"}
    assert all(p["status"] == "manual_pending" for p in posts)
    assert list((tmp_path / "data" / "outbox").glob("*/caption.txt"))


@needs_ffmpeg
def test_delivery_refuses_unapproved_clip(sup, tmp_path):
    clip_id = add_clip(sup, tmp_path, "b")
    asyncio.run(sup._deliver(clip_id))
    assert sup.db.query("SELECT * FROM posts") == []
    assert not (tmp_path / "data" / "outbox").exists()


@needs_ffmpeg
def test_dashboard_status_approve_and_reject(sup, tmp_path):
    from clipforge.review.dashboard import create_app

    first, second = add_clip(sup, tmp_path, "c"), add_clip(sup, tmp_path, "d")
    with TestClient(create_app(sup)) as client:
        assert "ClipForge" in client.get("/").text
        status = client.get("/api/status").json()
        assert [c["id"] for c in status["pending"]] == [second, first] and status["sessions"] == []
        assert client.get(f"/preview/{first}").headers["content-type"] == "video/mp4"
        assert client.post(f"/api/clips/{first}/approve").status_code == 200
        assert client.post(f"/api/clips/{first}/approve").status_code == 409
        assert client.post(f"/api/clips/{second}/reject").status_code == 200
        assert client.get("/preview/999").status_code == 404
        status = client.get("/api/status").json()
        assert status["pending"] == []
        assert {c["status"] for c in status["recent"]} == {"approved", "rejected"}
        assert status["recent"][0]["ready_s"] == 95.0


@needs_ffmpeg
def test_longcut_joins_clips_of_different_frame_rates(sup, tmp_path):
    from clipforge.render.longcut import build_longcut

    add_clip(sup, tmp_path, "e", seconds=24, score=90, status="approved", fps=30)
    add_clip(sup, tmp_path, "f", seconds=22, score=85, status="approved", fps=60)
    add_clip(sup, tmp_path, "g", seconds=20, score=70, status="pending", fps=30)
    add_clip(sup, tmp_path, "h", seconds=30, score=99, status="rejected")
    assert build_longcut("nobody", sup.cfg, sup.db) is None
    cut = build_longcut("kai cenat", sup.cfg, sup.db)
    info = ff.probe(cut["file_path"])
    assert 61 <= info["duration"] <= 90 and (info["width"], info["height"]) == (1080, 1920)
    assert cut["kind"] == "longcut" and cut["title"] == "3 times Kai Cenat lost it in GTA 6"
    assert cut["approval_status"] == "pending" and "rejected" not in cut["reason"]
    # A long cut is never used as a source for another long cut.
    assert build_longcut("kai cenat", sup.cfg, sup.db)["reason"] == cut["reason"]


@needs_ffmpeg
def test_reject_reason_is_saved_and_becomes_a_taste_example(sup, tmp_path):
    from clipforge.pipeline.process import taste_examples

    good, bad = add_clip(sup, tmp_path, "i"), add_clip(sup, tmp_path, "j")
    sup.db.update("clips", good, what_happens="He drives off the pier.")
    sup.db.update("clips", bad, what_happens="He reads donations.")

    async def run():
        await sup.approve_clip(good, "tester")
        await sup.reject_clip(bad, "boring, nothing happens")
        await asyncio.gather(*sup._background)

    asyncio.run(run())
    assert sup.db.get("clips", bad)["reject_reason"] == "boring, nothing happens"
    assert taste_examples(sup.db) == ["APPROVED: He drives off the pier.",
                                      "REJECTED (boring, nothing happens): He reads donations."]


@needs_ffmpeg
def test_two_quick_trim_presses_queue_and_stack(sup, tmp_path):
    """Pressing a trim button twice before the first render finishes must not
    corrupt the file: the presses run one after the other and both apply."""
    from clipforge.pipeline.process import rerender

    src = make_clip_file(tmp_path / "snap.mp4", seconds=40)
    out = tmp_path / "out" / "clip.mp4"
    out.parent.mkdir()
    clip_id = sup.db.insert("clips", streamer="Kai Cenat", platform="twitch", handle="kaicenat",
                            snapshot_path=str(src), start_s=10.0, end_s=25.0, layout="GAMEPLAY_BLUR",
                            file_path=str(out), preview_path=str(out), score=80, title="t", hook_text="",
                            transcript_json=[], hashtags_json=[], quality_flags_json=[], moment_ts=time.time())
    clip = sup.db.get("clips", clip_id)

    async def run():
        await asyncio.gather(rerender(clip, sup.cfg, sup.db, end_delta=3),
                             rerender(clip, sup.cfg, sup.db, end_delta=3))

    asyncio.run(run())
    final = sup.db.get("clips", clip_id)
    assert (final["start_s"], final["end_s"]) == (10.0, 31.0)
    assert 20.5 <= ff.probe(out)["duration"] <= 21.6
    assert not list(out.parent.glob("*.rendering.mp4"))
