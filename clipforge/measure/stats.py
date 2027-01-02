"""How good are the clips? Plain counts from the database, for `clipforge stats`
and the dashboard.

Small numbers are easy to over-read, so every share comes with the range it could
really be in (95%, Wilson), and nothing is recommended without enough decisions.
"""
from __future__ import annotations

import time
from collections import Counter
from math import sqrt

from ..db import Database
from ..pipeline.taste import about_taste, decided

ENOUGH = 10             # decisions a group needs before it is worth comparing
AUTO_MIN, AUTO_LOW = 20, 0.7        # what a score needs before it is offered for auto-post


def interval(yes: int, of: int, z: float = 1.96) -> tuple[float, float]:
    """The range the real share is probably in."""
    if not of:
        return 0.0, 1.0
    p, d = yes / of, 1 + z * z / of
    mid, half = (p + z * z / (2 * of)) / d, z * sqrt(p * (1 - p) / of + z * z / (4 * of * of)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def ranking(good: list[float], bad: list[float]) -> float | None:
    """How often a good clip scores above a bad one. 0.5 is a coin flip, 1 is perfect."""
    if not good or not bad:
        return None
    return sum((g > b) + 0.5 * (g == b) for g in good for b in bad) / (len(good) * len(bad))


def _groups(clips: list[dict], key) -> list[dict]:
    """How often clips were approved, per group. `key` names a clip's group; None leaves it out."""
    seen: dict[str, list[int]] = {}
    for c in clips:
        name = key(c)
        if name:
            row = seen.setdefault(name, [0, 0])
            row[0] += c["approval_status"] == "approved"
            row[1] += 1
    return [{"name": n, "approved": a, "of": of, "low": interval(a, of)[0], "high": interval(a, of)[1]}
            for n, (a, of) in sorted(seen.items(), key=lambda i: (-i[1][1], i[0]))]


def auto_score(clips: list[dict]) -> dict:
    """The lowest score at which auto-posting would be safe, if the data can say."""
    best = None
    for score in range(50, 100, 5):
        group = [c for c in clips if (c["score"] or 0) >= score]
        yes = sum(c["approval_status"] == "approved" for c in group)
        if len(group) >= AUTO_MIN and interval(yes, len(group))[0] >= AUTO_LOW:
            best = {"score": score, "approved": yes, "of": len(group)}
            break
    return best or {"score": None, "of": len(clips)}


def quality(db: Database, days: float = 14) -> dict:
    """Everything the page and the command show."""
    clips = about_taste(decided(db))
    combos = {r["clip_id"]: " + ".join(sorted((r.get("evidence") or {}).get("kinds") or []))
              for r in db.query("SELECT clip_id, evidence_json FROM candidates WHERE clip_id IS NOT NULL")}
    since = time.time() - days * 86400
    steps = {r["step"] or "?": r["n"] for r in db.query(
        "SELECT step, COUNT(*) AS n FROM candidates WHERE source = 'live' AND created_at > ? GROUP BY step", (since,))}
    scores = {s: [c["score"] or 0 for c in clips if c["approval_status"] == s] for s in ("approved", "rejected")}
    posts = {r["status"]: r["n"] for r in db.query(
        "SELECT status, COUNT(*) AS n FROM posts WHERE status NOT IN ('manual_pending', 'bundle_pending') GROUP BY status")}
    return {
        "approved": len(scores["approved"]), "of": len(clips),
        "ranking": ranking(scores["approved"], scores["rejected"]),
        "by_score": sorted(_groups(clips, lambda c: f"{int((c['score'] or 0) // 10 * 10)} to {int((c['score'] or 0) // 10 * 10) + 9}"),
                           key=lambda g: g["name"]),
        "by_kind": _groups(clips, lambda c: c["clip_type"] or "other"),
        "by_signals": _groups(clips, lambda c: combos.get(c["id"], "")),
        "by_streamer": _groups(clips, lambda c: c["streamer"]),
        "reasons": Counter(c["reject_reason"] for c in clips if c["reject_reason"]).most_common(),
        "steps": steps, "days": days, "posts": posts, "auto": auto_score(clips)}


STEPS = {"no_evidence": "not enough evidence", "same_moment": "same moment as another", "editor": "turned down by the AI",
         "duplicate": "already in another clip", "rendered": "made into a clip", "lost": "lost when the app stopped",
         "stale": "too old when its turn came", "unjudged": "never judged by the AI", "snapshot_failed": "no footage",
         "queued": "waiting", "held": "waiting for the AI", "judged": "being rendered", "timed_out": "took too long", "failed": "broke"}


def _line(g: dict) -> str:
    return (f"  {g['name']:<28}{g['approved']:>3} of {g['of']:<4} really between {g['low']:.0%} and {g['high']:.0%}"
            + ("" if g["of"] >= ENOUGH else "   (too few to compare)"))


def report(q: dict) -> str:
    lines = [f"You approved {q['approved']} of {q['of']} clips you judged."]
    if q["ranking"] is not None:
        lines.append(f"An approved clip scored above a rejected one {q['ranking']:.0%} of the time (50% is a coin flip).")
    for title, key in (("By score", "by_score"), ("By kind", "by_kind"), ("By signals", "by_signals"), ("By streamer", "by_streamer")):
        if q[key]:
            lines += ["", title] + [_line(g) for g in q[key]]
    if q["reasons"]:
        lines += ["", "Why you rejected: " + ", ".join(f"{r} {n}" for r, n in q["reasons"])]
    total = sum(q["steps"].values())
    if total:
        lines += ["", f"What happened to {total} moments in the last {q['days']:g} days"]
        lines += [f"  {STEPS.get(s, s):<28}{n:>5}" for s, n in sorted(q["steps"].items(), key=lambda i: -i[1])]
    if q["posts"]:
        lines += ["", "Posts: " + ", ".join(f"{s} {n}" for s, n in sorted(q["posts"].items()))]
    a = q["auto"]
    lines += ["", f"Auto-post: a score of {a['score']} looks safe ({a['approved']} of {a['of']} approved)." if a["score"] is not None else
              f"Auto-post: no score can be recommended yet. It takes {AUTO_MIN} decisions at that score or above, "
              f"nearly all approved. You have judged {a['of']} clips in all."]
    return "\n".join(lines)
