"""Waiting moments survive a restart, judged clips keep their footage and can be
replayed, and the quality numbers say how sure they are."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest
from test_posting import add_clip, sup  # noqa: F401 (fixture)

from clipforge.measure import evaluate, stats, testset
from clipforge.pipeline import process, taste
from clipforge.pipeline.process import MomentJob
from clipforge.pipeline.rank import RankResult
from clipforge.pipeline.transcribe import Transcript, Word


def waiting(sup, age_s=60, step="queued", footage=True, **fields):
    n = len(sup.db.query("SELECT id FROM candidates"))
    snap = sup.cfg.path("snapshots", f"kai_{n}.mp4")
    snap.parent.mkdir(parents=True, exist_ok=True)
    if footage:
        snap.write_bytes(b"v")
    moment = sup.db.insert("moments", peak_ts=1.0, status="queued")
    cid = sup.db.insert("candidates", source="live", step=step, moment_id=moment)
    job = MomentJob("Kai", "twitch", "kai", snap, 45.0, moment_ts=time.time() - age_s, moment_id=moment, candidate_id=cid,
                    chat_sample=["LMAO"], signals=["loud"], hype_peak=9.5, **fields)
    sup.db.update("candidates", cid, job_json=job.to_json())
    return cid, job


def step(sup, cid):
    return sup.db.get("candidates", cid)["step"]


def test_a_job_comes_back_as_it_was(sup):
    _, job = waiting(sup)
    job.transcript = Transcript(words=[Word("hi", 1, 2)])
    back = MomentJob.from_json(json.loads(json.dumps({**job.to_json(), "a_field_from_a_newer_version": 1})))
    assert back.transcript is None and isinstance(back.snapshot_path, Path)
    job.transcript = None
    assert back == job


def test_waiting_moments_go_on_after_a_restart(sup):
    fresh, _ = waiting(sup)
    held, _ = waiting(sup, age_s=3 * 3600, step="held")
    old, _ = waiting(sup, age_s=5 * 3600)
    no_file, _ = waiting(sup, footage=False)
    before_this = sup.db.insert("candidates", source="live", step="queued")         # saved before jobs were
    session = sup.db.insert("sessions", streamer="Kai", status="live")
    assert asyncio.run(sup.resume()) == 2 and sup.queue.qsize() == 2
    assert [step(sup, c) for c in (fresh, held, old, no_file, before_this)] == ["queued", "queued", "lost", "lost", "lost"]
    assert sup.db.get("sessions", session)["status"] == "interrupted"


def test_a_resumed_moment_is_not_dropped_as_stale(sup, monkeypatch):
    from clipforge import supervisor

    done = []

    async def made(job, cfg, db):
        done.append(job.candidate_id)
    monkeypatch.setattr(supervisor, "process_moment", made)
    cid, _ = waiting(sup, age_s=2 * 3600)
    late, job = waiting(sup, age_s=2 * 3600)
    sup.db.update("candidates", late, step="rendered")

    async def go():
        await sup.resume()
        await sup.submit(job)               # the same age without a restart: still too late
        worker = asyncio.create_task(sup._worker())
        await asyncio.wait_for(sup.queue.join(), 5)
        worker.cancel()
    asyncio.run(go())
    assert done == [cid] and step(sup, late) == "stale"


def test_a_clip_that_was_already_made_is_not_made_again(sup):
    cid, job = waiting(sup, step="judged")
    clip = add_clip(sup, moment_id=job.moment_id)
    assert asyncio.run(sup.resume()) == 0
    assert step(sup, cid) == "rendered" and sup.db.get("candidates", cid)["clip_id"] == clip
    process._made.clear()
    process.remember_clips(sup.db)
    origin = job.moment_ts - job.peak_offset_s
    assert process._already_clipped(job, origin + 1, origin + 8) and not process._already_clipped(job, origin + 100, origin + 110)
    process._made.clear()


def test_resume_can_be_switched_off(sup):
    sup.cfg.settings.pipeline.resume_minutes = 0
    cid, _ = waiting(sup)
    assert asyncio.run(sup.resume()) == 0 and step(sup, cid) == "lost"


def test_footage_of_unanswered_clips_is_not_deleted(sup):
    import os

    from clipforge.supervisor import cleanup_disk

    _, job = waiting(sup)
    _, other = waiting(sup)
    add_clip(sup, snapshot_path=str(job.snapshot_path))
    for p in (job.snapshot_path, other.snapshot_path):
        os.utime(p, (1, 1))
    cleanup_disk(sup.cfg, set(), sup._waiting_footage())
    assert job.snapshot_path.exists() and not other.snapshot_path.exists()


def judged(sup, status, monkeypatch, reason=None, **fields):
    cid, job = waiting(sup)
    clip = add_clip(sup, approval_status=status, what_happens=f"thing {cid}", clip_type="funny", snapshot_path=str(job.snapshot_path),
                    reject_reason=reason, transcript_json=[{"w": "hi", "start": 1, "end": 2, "prob": 1}], **fields)
    sup.db.update("candidates", cid, clip_id=clip, step="rendered")
    monkeypatch.setattr(testset.ff, "run", lambda args, timeout: Path(args[-1]).write_bytes(b"small"))
    return clip


def test_judged_clips_keep_their_footage_and_what_the_editor_was_told(sup, monkeypatch):
    clip = judged(sup, "approved", monkeypatch)
    pending = judged(sup, "pending", monkeypatch)
    assert testset.keep_decided(sup.cfg, sup.db) == 1 and testset.keep_decided(sup.cfg, sup.db) == 0
    folder = testset.decided_folder(sup.cfg)
    saved = json.loads((folder / f"{clip}.json").read_text())
    assert saved["chat_sample"] == ["LMAO"] and saved["words"][0]["w"] == "hi" and "partial" not in saved
    assert not (folder / f"{pending}.mp4").exists()


def test_replaying_decisions_only_uses_what_was_known_before_each(sup, monkeypatch):
    good = judged(sup, "approved", monkeypatch)
    bad = judged(sup, "rejected", monkeypatch, reason="boring, nothing happens")
    judged(sup, "rejected", monkeypatch, reason="bad layout or video")       # says nothing about the moment
    testset.keep_decided(sup.cfg, sup.db)
    seen = []

    async def judge(job, cfg, db, *, taste, cache_dir):
        assert job.candidate_id is None and job.transcript.words[0].w == "hi"
        seen.append([e.text for e in taste])
        first = "1.mp4" in str(job.snapshot_path)
        result = RankResult(category="funny", reason="r")
        return process.Judgment(result, 80 if first else 40, not first, 0, 1, "", [], job.transcript, {}, {},
                                {"calls": 0, "cost": 0.0})
    monkeypatch.setattr(evaluate.process, "judge_moment", judge)
    r = asyncio.run(evaluate.run_mine(sup.cfg, sup.db))
    assert [x["clip"] for x in r["rows"]] == [good, bad] and (r["kept_good"], r["kept_bad"]) == (1, 0)
    assert sorted(map(len, seen)) == [0, 1] and r["ranking"] == 1
    assert "1/2 (50%)" in evaluate.report_mine(r) and "too few" in evaluate.report_mine(r)
    with pytest.raises(ValueError):
        asyncio.run(evaluate.run_mine(sup.cfg, sup.db, max_cost=0.001))


def test_the_numbers_say_how_sure_they_are(sup):
    assert stats.ranking([3], [1, 3]) == 0.75 and stats.ranking([], [1]) is None
    low, high = stats.interval(4, 8)
    assert 0.2 < low < 0.25 and 0.75 < high < 0.8 and stats.interval(0, 0) == (0, 1)
    for i in range(4):
        add_clip(sup, score=70, approval_status="approved" if i else "rejected", what_happens="x", clip_type="funny")
    q = stats.quality(sup.db)
    assert (q["approved"], q["of"]) == (3, 4) and q["auto"]["score"] is None
    assert "too few to compare" in stats.report(q) and "no score can be recommended" in stats.report(q)


def test_a_safe_score_is_offered_once_the_data_supports_it(sup):
    for i in range(30):
        add_clip(sup, score=88, approval_status="approved" if i else "rejected", what_happens="x")
        add_clip(sup, score=60, approval_status="rejected", what_happens="x")
    assert stats.quality(sup.db)["auto"] == {"score": 65, "approved": 29, "of": 30}


def test_a_kind_can_be_switched_off(sup):
    from types import SimpleNamespace

    from clipforge.pipeline.rank import failed_check

    r = RankResult(category="other", hook=8, payoff=8, standalone=8)
    ctx = SimpleNamespace(words=[], frames=[])
    assert "switched off" not in failed_check(r, ctx, sup.cfg)
    sup.cfg.settings.rank.skip_kinds = ["other"]
    assert "switched off" in failed_check(r, ctx, sup.cfg)
