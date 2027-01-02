"""Finding the liked parts of an old video, and downloading only those parts."""
from __future__ import annotations

import asyncio
import subprocess
from types import SimpleNamespace

import pytest
from test_posting import sup  # noqa: F401 (fixture)
from typer.testing import CliRunner

from clipforge import cli
from clipforge.old_videos import popular


@pytest.mark.parametrize("text, want", [("1:02:30", 3750), ("62:30", 3750), ("3750", 3750), ("0:05.5", 5.5)])
def test_times_are_read_the_way_people_write_them(text, want):
    assert popular.seconds(text) == want


@pytest.mark.parametrize("text", ["", "abc", "1:2:3:4", "-5"])
def test_a_bad_time_is_refused(text):
    with pytest.raises(ValueError):
        popular.seconds(text)


def heat(*values):
    return [{"start_time": i * 10.0, "end_time": i * 10.0 + 10, "value": v} for i, v in enumerate(values)]


def test_replay_peaks_leave_out_the_opening_and_can_be_the_last_part():
    assert [p["at"] for p in popular.heat_peaks(heat(1.0, 0.2, 0.6, 0.3, 0.1, 0.9))] == [25.0, 55.0]
    assert popular.heat_peaks([]) == []


def test_viewer_clips_of_one_moment_count_together():
    clips = [{"video_id": "7", "vod_offset": 100, "duration": 30, "view_count": 50, "title": "a"},
             {"video_id": "7", "vod_offset": 120, "duration": 20, "view_count": 500, "title": "b"},
             {"video_id": "7", "vod_offset": 900, "duration": 30, "view_count": 80, "title": "c"},
             {"video_id": "8", "vod_offset": 100, "duration": 30, "view_count": 9999, "title": "another video"},
             {"video_id": "7", "vod_offset": None, "duration": 30, "view_count": 9999, "title": "no place in the video"}]
    first, second = popular.clip_peaks(clips, "7")
    assert first["at"] == 134 and first["strength"] == 550 and first["titles"] == ["a", "b"]
    assert second["strength"] == 80


def test_only_the_strongest_of_close_peaks_stays_and_the_rest_is_in_time_order():
    peaks = [{"at": t, "strength": s} for t, s in ((500, 5), (100, 9), (130, 8), (900, 1))]
    assert [p["at"] for p in popular.apart(peaks, 2)] == [100, 500]


def fake_ytdlp(monkeypatch, stdout="C:/v/part.mp4\n", code=0, err=""):
    calls = []
    monkeypatch.setattr(popular.ff, "tool", lambda name: name)
    monkeypatch.setattr(popular.subprocess, "run", lambda args, **k: calls.append(args) or
                        subprocess.CompletedProcess(args, code, stdout, err))
    return calls


def test_a_part_is_asked_for_by_time_and_a_whole_video_is_not(monkeypatch, tmp_path):
    calls = fake_ytdlp(monkeypatch)
    popular.download("https://x/v", tmp_path, 60, 120)
    popular.download("https://x/v", tmp_path, 60)
    popular.download("https://x/v", tmp_path)
    assert calls[0][calls[0].index("--download-sections") + 1] == "*60-120"
    assert calls[1][calls[1].index("--download-sections") + 1] == "*60-inf"
    assert "--download-sections" not in calls[2]
    assert all(c[-2:] == ["--", "https://x/v"] for c in calls)      # a url can never be read as an option


def test_a_failed_download_says_why(monkeypatch, tmp_path):
    fake_ytdlp(monkeypatch, stdout="", code=1, err="ERROR: this video is private")
    with pytest.raises(RuntimeError, match="private"):
        popular.download("https://x/v", tmp_path)


def test_a_liked_moment_is_judged_like_any_other_and_kept_apart_from_live_numbers(sup, monkeypatch, tmp_path):
    asked, judged = [], []
    ev = {"passed": False, "lines": ["loud"], "kinds": ["voice"]}
    gate = SimpleNamespace(engine=SimpleNamespace(hype_history={184: 9.0, 100: 50.0}), lag=0, evidence=lambda *a: dict(ev),
                           candidate_fields=lambda trigger, step, e: {"step": step, "peak_ts": trigger.peak_ts},
                           make_job=lambda trigger, snap, t0, e, candidate_id: SimpleNamespace(candidate_id=candidate_id, evidence=e))
    monkeypatch.setattr(popular, "download", lambda url, folder, start, end: asked.append((start, end)) or tmp_path / "v.mp4")
    monkeypatch.setattr(popular, "load_video", lambda *a: SimpleNamespace(end=225.0, cut=lambda *a: tmp_path / "cut.mp4"))
    monkeypatch.setattr(popular, "simulate", lambda *a, **k: (gate, None))

    async def judge(job, cfg, db):
        judged.append(job)
        return None if len(judged) == 1 else {"id": 1}

    monkeypatch.setattr(popular, "process_moment", judge)
    moments = [{"at": 1000.0, "strength": 5, "why": "watched a lot"}, {"at": 2000.0, "strength": 4, "why": "replayed"}]
    clips = asyncio.run(popular.clip_popular("https://x/v", moments, sup.cfg, sup.db, streamer="Kai"))
    assert asked == [(820.0, 1045.0), (1820.0, 2045.0)]
    assert clips == [{"id": 1}]                                      # the editor turned the first one down
    rows = sup.db.query("SELECT source, peak_ts FROM candidates")
    assert [r["source"] for r in rows] == ["popular", "popular"]
    assert rows[0]["peak_ts"] == 184                                 # the liveliest second near the spot, not the one far away
    assert judged[0].evidence["lines"][0] == "watched a lot" and judged[0].footage_ts == 1000.0


def test_part_options_need_a_url(monkeypatch):
    monkeypatch.setattr(cli, "setup_logging", lambda *a: None)
    out = CliRunner().invoke(cli.app, ["replay", "some_file.mp4", "--popular", "2"])
    assert out.exit_code != 0 and "need a URL" in out.output
