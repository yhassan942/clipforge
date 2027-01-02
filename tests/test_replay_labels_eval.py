"""Stage 1: replay decides like live, every candidate is recorded, labels are
blind and split by channel, and eval is repeatable and free the second time."""
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from clipforge.measure import evaluate, testset
from clipforge.old_videos import replay
from clipforge.detect.detector import MomentTrigger
from clipforge.pipeline import process as process_mod
from clipforge.pipeline import rank as rank_mod
from clipforge.pipeline.process import MomentJob
from clipforge.pipeline.transcribe import Transcript, Word
from clipforge.old_videos.replay import Recording, SegmentSignals, simulate
from clipforge.watch import LiveStatus
from test_evidence_and_edit import make_session, make_source, needs_ffmpeg, sup  # noqa: F401
from test_held_moments_and_text_fit import alerts, api, make_job, run_worker  # noqa: F401

T0 = 1_800_000_000.0


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def recording(name="r", loud=(300,), said=(), clips=(), chat=(), cuts=(), minutes=10, handle="lacy", base=T0):
    """A quiet stream with loud spikes, spoken lines, screen changes and viewer clips at given seconds."""
    segs = []
    for a in range(0, minutes * 60, 10):
        audio = [-30.0 + (i % 3) * 0.2 for i in range(10)]
        for t in loud:
            for i in range(10):
                if t <= a + i < t + 4:
                    audio[i] = -5.0
        words = [Word(w, t - a + i * 0.3, t - a + i * 0.3 + 0.25) for t, text in said if a <= t < a + 10
                 for i, w in enumerate(text.split())]
        segs.append(SegmentSignals(base + a, base + a + 10, audio,
                                   [20.0 if a + i in cuts else 1.0 for i in range(10)], words))
    return Recording(name, LiveStatus("Lacy", "twitch", handle, user_id="1"), segs,
                     chat=[(base + t, text, "u") for t, text in chat],
                     viewer_clips=[{"id": f"c{i}", "created_at": iso(base + t), "title": f"t{i}", "view_count": 5}
                                   for i, t in enumerate(clips)])


def steps(rec, cfg):
    return [(round(d.trigger.peak_ts - rec.start), d.step) for d in simulate(rec, cfg)[1]]


# ---- replay takes the live path -----------------------------------------------------

def test_replay_applies_the_evidence_gate(sup):
    got = steps(recording(loud=(300, 420), said=[(301, "oh my god")], cuts=(302,)), sup.cfg)
    assert [s for _, s in got] == ["passed", "no_evidence"]
    assert abs(got[0][0] - 300) <= 5


def test_replay_uses_viewer_clips_and_context(sup):
    rec = recording(loud=(), clips=(325, 326, 328), said=[(250, "we were talking about cars")])
    (d,) = simulate(rec, sup.cfg)[1]
    assert d.step == "passed" and d.trigger.reason == "viewer_clips"
    assert d.job.viewer_titles == ["t0", "t1", "t2"]
    assert any("talking about cars" in line for line in d.job.context_lines)


def test_replay_ignores_viewer_clips_from_before_the_session(sup):
    assert steps(recording(loud=(), clips=(-170, -168, -165)), sup.cfg) == []


def test_replay_gives_the_gate_nothing_from_the_future(sup, monkeypatch):
    from clipforge.detect.gate import MomentGate, parse_time
    rec = recording(loud=(300,), said=[(301, "oh my god")], clips=(500, 505), chat=[(t, "hi") for t in range(0, 600, 7)])
    real = MomentGate.evidence
    seen = []

    def spy(self, peak, now):
        latest = max([*self.engine.audio, *self.engine.chat.count, *(w.start for w in self.transcript.words),
                      *(c["ts"] for c in self.viewer_clips.values())])
        seen.append(now - latest)
        return real(self, peak, now)
    monkeypatch.setattr(MomentGate, "evidence", spy)
    simulate(rec, sup.cfg)
    assert seen and min(seen) >= 0
    assert parse_time(iso(T0)) == T0


def test_live_session_and_replay_decide_the_same(sup, monkeypatch):
    """Feed one recording to a real ChannelSession on a fake clock and to replay."""
    from clipforge.capture import session as session_mod
    rec = recording(loud=(200, 300, 330, 470), said=[(301, "oh my god"), (471, "clip that")], clips=(302, 306), cuts=(201,))
    clock = [rec.start]
    monkeypatch.setattr(session_mod.time, "time", lambda: clock[0])
    live = make_session(sup)
    live.started = live._last_calibration = rec.start
    waiting = []
    for now in range(int(rec.start), int(rec.end) + 60):
        clock[0] = float(now)
        for seg in rec.segments:
            if seg.end == now:
                live.engine.add_audio(int(seg.start), seg.audio)
                live.engine.add_motion(int(seg.start), seg.motion)
                live.transcript.add(seg.start, seg.words)
        cursor = now - live.lag
        triggers = [live.tick(cursor)] if rec.start <= cursor <= rec.end else []
        if (now - int(rec.start)) % 30 == 0:
            ready = [c for c in rec.viewer_clips if replay.parse_time(c["created_at"]) + 30 <= now]
            triggers += live.viewer_triggers(now) if live.add_viewer_clips(ready, now) else []
        for t in filter(None, triggers):
            if live.open_candidate(t):
                waiting.append(t)
            else:
                live._record(t, "same_moment")
        for t in [t for t in waiting if t.peak_ts + sup.cfg.settings.signals.evidence_wait_s <= now]:
            waiting.remove(t)
            live._record(t, *live.decide(t, now))
        live.maintain(cursor, now)
    from_live = sup.db.query("SELECT * FROM candidates ORDER BY peak_ts, id")
    from_replay = simulate(rec, sup.cfg)[1]
    assert len(from_live) >= 3
    assert [(c["peak_ts"], c["step"], c["evidence"]["kinds"]) for c in from_live] == \
           [(d.trigger.peak_ts, d.step, d.evidence.get("kinds")) for d in from_replay]


def test_segments_after_ten_restarts_stay_in_order(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(replay.ff, "probe", lambda p: {"duration": 10.0})
    names = [f"r{n}_00000.ts" for n in range(1, 12)] + ["r11_00001.ts"]
    for i, name in enumerate(names):
        (tmp_path / name).write_bytes(b"x")
        os.utime(tmp_path / name, (T0 + i * 30, T0 + i * 30))
    assert [s.path.name for s in replay.segment_times(tmp_path)] == names


# ---- every candidate leaves a record ---------------------------------------------------

def test_gate_drops_are_recorded_with_their_evidence(sup):
    s = make_session(sup)
    sup.cfg.settings.signals.evidence_wait_s = 0
    now = int(time.time())

    async def go():
        await s._consider(MomentTrigger(now - 9, now - 8, now - 5, 4.0, {"audio_z": 3.0}))
        s._accepted.append(now - 200.0)
        await s._consider(MomentTrigger(now - 191, now - 190, now - 189, 4.0))
    asyncio.run(go())
    first, second = sup.db.query("SELECT * FROM candidates ORDER BY id")
    assert first["step"] == "no_evidence" and first["evidence"]["passed"] is False
    assert first["components"] == {"audio_z": 3.0} and first["hype_peak"] == 4.0
    assert second["step"] == "same_moment"


@needs_ffmpeg
def test_editor_rejection_stores_ratings_reason_and_cost(sup, api, tmp_path, monkeypatch):
    api.replies = ['{"score": 30, "verdict": "skip", "hook": 2, "payoff": 3, "standalone": 4, "keep": false, "reason": "small talk"}']
    monkeypatch.setattr(process_mod, "transcribe", lambda p: Transcript())
    cid = sup.db.insert("candidates", source="live", step="queued")
    job = MomentJob("Lacy", "twitch", "lacy", make_source(tmp_path / "x.mp4"), 6, candidate_id=cid)
    assert asyncio.run(process_mod.process_moment(job, sup.cfg, sup.db)) is None
    row = sup.db.get("candidates", cid)
    assert (row["step"], row["reason"], row["verdict"]) == ("editor", "small talk", "skip")
    assert (row["ratings"]["hook"], row["ratings"]["payoff"], row["ratings"]["standalone"]) == (2, 3, 4)


@pytest.mark.parametrize("error,step", [(RuntimeError("boom"), "failed"), (rank_mod.NotJudged("down"), "unjudged")])
def test_worker_drops_are_recorded(sup, tmp_path, monkeypatch, alerts, error, step):
    from clipforge import supervisor as sup_mod

    async def process(job, cfg, db):
        raise error
    monkeypatch.setattr(sup_mod, "process_moment", process)
    job = make_job(sup, tmp_path, moment_ts=time.time() - 15 * 60 + 0.3)
    job.candidate_id = sup.db.insert("candidates", source="live", step="queued")
    run_worker(sup, job, lambda: sup.stats["failed"] + sup.stats["dropped_unjudged"] + sup.stats["dropped_stale"] == 1)
    row = sup.db.get("candidates", job.candidate_id)
    assert row["step"] in (step, "stale" if step == "unjudged" else step) and row["reason"]


# ---- reply cache ---------------------------------------------------------------------

def test_cached_reply_is_free_and_any_change_misses(sup, api, tmp_path):
    from test_evidence_and_edit import make_ctx

    def ask(**kw):
        ctx = make_ctx(tmp_path)
        ctx.cache_dir = tmp_path / "cache"
        for k, v in kw.items():
            setattr(ctx, k, v)
        result = asyncio.run(rank_mod.rank(ctx, sup.cfg, sup.db))
        return result, ctx.usage
    a, first = ask()
    b, second = ask()
    assert a == b and (first["calls"], second["calls"], second["cached"]) == (2, 0, 2) and len(api.calls) == 2      # triage and judge
    assert ask(streamer="Other")[1]["calls"] == 2
    frame = tmp_path / "f0.jpg"
    real = Path.read_bytes
    try:
        Path.read_bytes = lambda self: b"other" if self == frame else real(self)
        assert ask()[1]["calls"] == 2                      # same prompt, different picture
    finally:
        Path.read_bytes = real
    sup.db.add_llm_usage(1, 1, 99)                          # budget gone: stored replies still work
    assert ask()[1]["cached"] == 2
    with pytest.raises(rank_mod.NotJudged):
        ask(streamer="New")


# ---- the test set and its labels --------------------------------------------------------

def test_channels_are_never_split_and_about_a_third_is_held_back():
    counts = {f"c{i}": n for i, n in enumerate([14, 12, 11, 9, 8, 7, 5, 4, 3, 3, 2, 2])}
    split = testset.split_channels(counts)
    held = sum(n for c, n in counts.items() if split[c] == "holdout") / sum(counts.values())
    assert set(split) == set(counts) and 0.25 <= held <= 0.42
    assert split == testset.split_channels(dict(reversed(counts.items())))


def test_choose_mixes_sources_and_drops_near_duplicates():
    found = {"a": [{"peak": 100.0 + i, "origin": "detector", "views": 0, "rank": i} for i in range(30)],
             "b": [{"peak": 500.0, "origin": "viewers", "views": 9, "rank": 9}]}
    chosen = testset.choose(found, {"a": "x", "b": "y"}, 10)
    assert sorted(m["recording"] for m in chosen) == ["a", "b"]


def test_moments_in_a_recording_gap_are_not_offered(sup):
    rec = recording(minutes=10)
    rec.segments = [s for s in rec.segments if not 200 <= s.start - T0 < 240]
    past = {"detector": [T0 + 150, T0 + 230, T0 + 255, T0 + 300, T0 + 599]}
    assert [m["peak"] - T0 for m in testset.find_candidates(rec, sup.cfg, past)] == [150, 300]


def add_moment(sup, tmp_path, peak=T0 + 300, **kw):
    video = tmp_path / "p.mp4"
    video.write_bytes(b"x")
    row = dict(recording="r", channel="lacy", streamer="Lacy", peak_ts=peak, origin="viewers", views=9000,
               split="tune", preview_path=str(video), preview_peak_s=45.0)
    return sup.db.insert("test_moments", **{**row, **kw})


def test_label_page_saves_undoes_and_hides_hints(sup, tmp_path):
    first, second = add_moment(sup, tmp_path), add_moment(sup, tmp_path, T0 + 400, split="holdout")
    app = FastAPI()
    app.include_router(testset_router(sup))
    web = TestClient(app)
    shown = web.get("/api/label/next").json()
    assert shown["moment"] == {"id": first, "streamer": "Lacy", "peak": 45.0}      # no origin, views, split or score
    assert web.post(f"/api/label/{first}", json={"label": "good", "kind": "funny", "reason": "ha"}).status_code == 200
    assert web.get("/api/label/next").json()["moment"]["id"] == second
    row = sup.db.get("test_moments", first)
    assert (row["label"], row["kind"], row["reason"]) == ("good", "funny", "ha")
    saved = (testset.home(sup.cfg) / "labels.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(saved[0])["label"] == "good"
    web.post(f"/api/label/{first}", json={"label": None})
    assert sup.db.get("test_moments", first)["label"] is None
    assert web.post(f"/api/label/{first}", json={"label": "great"}).status_code == 422
    assert web.get(f"/label/video/{first}").status_code == 200 and "Good (G)" in web.get("/label").text


def testset_router(sup):
    from clipforge.measure.label import label_router
    return label_router(sup.db, sup.cfg)


testset_router.__test__ = False


# ---- eval ---------------------------------------------------------------------------------

@pytest.fixture
def labeled(sup, api, tmp_path, monkeypatch):
    """Tuning: a good moment that passes, a bad one that passes, a good one the
    gate drops, a good one nothing detected. Plus one held-back moment."""
    src = make_source(tmp_path / "x.mp4")
    recs = {"r": recording("r", loud=(200, 320, 440), said=[(201, "oh my god"), (321, "oh my god")],
                           cuts=(202, 322)),
            "h": recording("h", loud=(200,), said=[(201, "oh my god")], cuts=(202,), handle="other")}
    for rec in recs.values():
        def cut(t0, t1, out, rec=rec):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(src.read_bytes())
            return out
        rec.cut = cut
    loaded = []
    monkeypatch.setattr(evaluate, "recording_info", lambda cfg: {"r": {}, "h": {}})
    monkeypatch.setattr(evaluate, "load_recording", lambda n, i, c: loaded.append(n) or recs[n])
    monkeypatch.setattr(evaluate.process, "transcribe", lambda p: Transcript(words=[Word("hi", 1, 2)]))
    for t, label in ((201, "good"), (321, "bad"), (441, "good"), (560, "good"), (100, "skip")):
        add_moment(sup, tmp_path, T0 + t, label=label)
    add_moment(sup, tmp_path, T0 + 201, recording="h", channel="other", split="holdout", label="good")
    return loaded


@needs_ffmpeg
def test_eval_counts_and_second_run_is_identical_and_free(sup, api, labeled):
    api.replies = ['{"verdict": "post", "title": "t", "hook": 8, "payoff": 9, "standalone": 8, "quote": "hi", "quote_s": 1}']
    first = asyncio.run(evaluate.run_eval(sup.cfg, sup.db))
    saved = (testset.home(sup.cfg) / "eval_tune.json").read_bytes()
    assert (first["good"], first["bad"], first["kept_good"], first["kept_bad"]) == (3, 1, 1, 1)
    assert first["good_lost_at"] == {"detector": 1, "no_evidence": 1}
    assert first["paid_calls"] == 4 and set(labeled) == {"r"}          # held-back data never loaded
    text = evaluate.report(first)
    assert "Precision  1/2 (50%)" in text and "Recall     1/3 (33%)" in text

    api.replies = [RuntimeError("the API must not be called")]
    second = asyncio.run(evaluate.run_eval(sup.cfg, sup.db))
    assert second["paid_calls"] == 0 and second["paid_usd"] == 0
    assert (testset.home(sup.cfg) / "eval_tune.json").read_bytes() == saved


@needs_ffmpeg
def test_eval_uses_the_held_back_split_only_when_asked(sup, api, labeled):
    api.replies = ['{"score": 20, "verdict": "skip"}']
    result = asyncio.run(evaluate.run_eval(sup.cfg, sup.db, "holdout"))
    assert set(labeled) == {"h"} and result["good_lost_at"] == {"editor": 1}


@needs_ffmpeg
def test_eval_refuses_expensive_runs_and_flags_missing_verdicts(sup, api, labeled):
    with pytest.raises(ValueError, match="limit"):
        asyncio.run(evaluate.run_eval(sup.cfg, sup.db, max_cost=0.001))
    assert api.calls == []
    api.replies = [RuntimeError("down")]
    result = asyncio.run(evaluate.run_eval(sup.cfg, sup.db))
    assert result["unjudged"] == 2 and "WARNING" in evaluate.report(result)
