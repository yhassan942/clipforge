"""`clipforge eval`: how well the pipeline agrees with the owner's labels.

Each recording is replayed through the live gate, and what passes goes to the
AI editor with every reply cached, so a repeat run is identical and free.
Only the tuning channels are used unless the held-back split is asked for.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

from .config import Config
from .db import Database
from .pipeline import process
from .pipeline.rank import NotJudged
from .pipeline.transcribe import Transcript, Word
from .replay import Decision, Recording, simulate
from .testset import home, load_recording, recording_info
from .util.log import get_logger

log = get_logger("eval")
MATCH_S = 20                  # a decision this close to a labeled moment is about that moment
EST_COST_PER_CALL = 0.004            # triage plus judge
PARALLEL = 3


def match(peak: float, decisions: list[Decision]) -> Decision | None:
    """The decision about a labeled moment: one that passed if any, else the nearest."""
    near = [d for d in decisions if abs(d.trigger.peak_ts - peak) <= MATCH_S]
    return min(near, key=lambda d: (d.step != "passed", abs(d.trigger.peak_ts - peak)), default=None)


async def judge(rec: Recording, d: Decision, cfg: Config, db: Database) -> tuple[str, dict]:
    """(step, details) for one moment that passed the gate."""
    c, peak = cfg.settings.clip, d.trigger.peak_ts
    cache = home(cfg) / "cache"
    snap = home(cfg) / "work" / f"{rec.name}_{peak}.mp4"
    model = cfg.settings.transcribe.model_dump_json()
    key = hashlib.sha256(f"{rec.name}|{peak}|{c.pre_roll_s}|{c.post_roll_s}|{model}".encode()).hexdigest()
    heard = cache / "speech" / f"{key}.json"
    job = d.job
    job.snapshot_path = await asyncio.to_thread(rec.cut, peak - c.pre_roll_s, peak + c.post_roll_s, snap)
    try:
        # Speech is cached: Whisper on a GPU can differ slightly between runs,
        # and one changed word would mean paying for a new reply.
        if heard.exists():
            job.transcript = Transcript(words=[Word(*w) for w in json.loads(heard.read_text(encoding="utf-8"))])
        else:
            job.transcript = await asyncio.to_thread(process.transcribe, snap)
            heard.parent.mkdir(parents=True, exist_ok=True)
            heard.write_text(json.dumps([[w.w, w.start, w.end, w.prob] for w in job.transcript.words]),
                             encoding="utf-8")
        # Examples come from other tuning channels only, so the editor never
        # sees an answer about the channel it is judging. Approvals are left
        # out: they grow over time, which would make runs differ.
        taste = process.labeled_examples(db, rec.status.handle.lower())
        j = await process.judge_moment(job, cfg, db, taste=taste, cache_dir=cache / "llm")
    except NotJudged as exc:
        return "unjudged", {"reason": str(exc)}
    finally:
        snap.unlink(missing_ok=True)
    return "editor" if j.rejected else "kept", {
        "score": j.score, "verdict": j.result.verdict, "reason": j.result.reason,
        "what_happens": j.result.what_happens, "hook": j.result.hook, "payoff": j.result.payoff,
        "standalone": j.result.standalone, "kind_ai": j.result.category, "by": j.result.source, "usage": j.usage}


async def run_eval(cfg: Config, db: Database, split: str = "tune", *, max_cost: float = 1.0,
                   gate_only: bool = False) -> dict:
    labeled = db.query("SELECT * FROM test_moments WHERE split = ? AND label IN ('good', 'bad') "
                       "ORDER BY recording, peak_ts", (split,))
    info = recording_info(cfg)
    work: list[tuple[dict, Recording, Decision | None]] = []
    extra = passes = 0
    seconds = 0.0
    for name in sorted({m["recording"] for m in labeled}):
        rec = await asyncio.to_thread(load_recording, name, info[name], cfg)
        _, decisions = await asyncio.to_thread(simulate, rec, cfg)
        mine = [(m, rec, match(m["peak_ts"], decisions)) for m in labeled if m["recording"] == name]
        work += mine
        matched = {id(d) for _, _, d in mine}
        passes += sum(d.step == "passed" for d in decisions)
        seconds += rec.end - rec.start
        extra += sum(d.step == "passed" and id(d) not in matched for d in decisions)

    passed = [(m, rec, d) for m, rec, d in work if d and d.step == "passed"]
    if gate_only:
        passed = []
    if len(passed) * EST_COST_PER_CALL > max_cost:
        raise ValueError(f"{len(passed)} AI calls could cost about ${len(passed) * EST_COST_PER_CALL:.2f}, "
                         f"over the ${max_cost:.2f} limit")
    limit = asyncio.Semaphore(PARALLEL)

    async def one(rec: Recording, d: Decision) -> tuple[str, dict]:
        async with limit:
            return await judge(rec, d, cfg, db)

    unique = {id(d): (rec, d) for _, rec, d in passed}
    verdicts = dict(zip(unique, await asyncio.gather(*(one(rec, d) for rec, d in unique.values()))))

    rows = []
    for m, rec, d in work:
        step, detail = ("detector", {}) if d is None else (d.step, {})
        if id(d) in verdicts:
            step, detail = verdicts[id(d)]
        rows.append({"recording": m["recording"], "channel": m["channel"], "peak_ts": m["peak_ts"],
                     "origin": m["origin"], "label": m["label"], "kind": m["kind"], "step": step,
                     "chat": bool(rec.chat), "signals": d.evidence.get("kinds", []) if d else [],
                     **{k: v for k, v in detail.items() if k != "usage"}})
    usages = [v[1]["usage"] for v in verdicts.values() if "usage" in v[1]]
    result = {"split": split, **summarize(rows), "passed_unlabeled": extra, "gate_only": gate_only,
              "candidates_per_hour": round(passes / max(seconds / 3600, 1e-9), 1), "judged": len(usages),
              "tokens_per_candidate": round(sum(u["input"] + u["output"] for u in usages) / max(1, len(usages))),
              "cost_per_candidate": round(sum(u["cost"] for u in usages) / max(1, len(usages)), 6), "rows": rows}
    out = home(cfg) / f"{'gate' if gate_only else 'eval'}_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    # What this run really paid is not part of the result, so repeat runs compare equal.
    result["paid_calls"] = sum(u["calls"] for u in usages)
    result["paid_usd"] = sum(u["cost"] for u in usages if u["calls"])
    return result


def summarize(rows: list[dict]) -> dict:
    good = [r for r in rows if r["label"] == "good"]
    bad = [r for r in rows if r["label"] == "bad"]
    past_gate = ("passed", "kept", "editor", "unjudged")
    return {"good": len(good), "bad": len(bad),
            "kept_good": sum(r["step"] == "kept" for r in good), "kept_bad": sum(r["step"] == "kept" for r in bad),
            "gate_good": sum(r["step"] in past_gate for r in good),
            "gate_bad": sum(r["step"] in past_gate for r in bad),
            "unjudged": sum(r["step"] == "unjudged" for r in rows),
            "good_lost_at": dict(sorted(Counter(r["step"] for r in good if r["step"] != "kept").items())),
            "bad_dropped_at": dict(sorted(Counter(r["step"] for r in bad if r["step"] != "kept").items()))}


def _share(n: int, of: int) -> str:
    return f"{n}/{of} ({n / of:.0%})" if of else f"{n}/{of}"


def report(r: dict) -> str:
    lines = [f"Split: {r['split']}   labeled: {r['good']} good, {r['bad']} bad",
             f"Precision  {_share(r['kept_good'], r['kept_good'] + r['kept_bad'])}  of moments passed were good",
             f"Recall     {_share(r['kept_good'], r['good'])}  of good moments were kept",
             f"Gate       keeps {_share(r['gate_good'], r['good'])} good, "
             f"drops {_share(r['bad'] - r['gate_bad'], r['bad'])} bad",
             f"Good moments lost at: {r['good_lost_at'] or 'none'}",
             f"Bad moments dropped at: {r['bad_dropped_at'] or 'none'}",
             f"Per judged candidate: {r['tokens_per_candidate']} tokens, ${r['cost_per_candidate']:.5f}",
             f"Passed the gate but not labeled (not judged): {r['passed_unlabeled']}"]
    if r["gate_only"]:
        lines = [lines[0], lines[3], f"Good moments lost at: { {k: v for k, v in r['good_lost_at'].items() if k != 'passed'} or 'none'}",
                 f"Bad moments dropped at: { {k: v for k, v in r['bad_dropped_at'].items() if k != 'passed'} or 'none'}"]
    lines.append(f"The gate sends {r['candidates_per_hour']} moments per stream-hour to the AI")
    quiet = [x for x in r["rows"] if not x["chat"]]
    if quiet:
        lines.append(f"No chat log for {len(quiet)} of {len(r['rows'])} moments, so chat could not count for them")
    if r["unjudged"]:
        lines.append(f"WARNING: {r['unjudged']} moments got no AI verdict, so these numbers are incomplete")
    lines.append(f"This run: {r['paid_calls']} new API calls, ${r['paid_usd']:.4f}")
    return "\n".join(lines)
