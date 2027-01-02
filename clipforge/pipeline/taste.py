"""Learns what the owner likes from the clips they approve and reject.

After every few decisions the AI compares the two groups and writes short rules.
A second call, not told what the owner decided, lists the clips each rule fits.
Code counts: a rule needs two clips behind it and must fit its own group at least
twice as often as the other, or it is thrown away.
The rules go to the editor with every new moment.

Each clip also gets three tags (is the streamer on camera, what carries the clip,
what kind of line it has). Code counts how often the owner approves each tag and
moves the score of new clips by that, so the counting never depends on the AI.
The facts about each clip are
kept in data/taste.json, because the footage itself is deleted after a day.
"""
from __future__ import annotations

import asyncio
import base64
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

from ..config import Config
from ..db import Database
from ..util import ffmpeg as ff
from ..util.log import get_logger
from . import rank as ai

log = get_logger("pipeline.taste")
LEARN_EVERY = 3         # decisions between updates
MIN_EACH = 2            # approved and rejected clips needed before learning anything
MAX_EACH = 25           # newest clips of each group shown to the AI
TAGS = {"on_camera": ("yes", "no"), "carried_by": ("words", "reaction", "screen"),
        "line": ("joke", "comeback", "opinion", "disbelief", "comment", "none")}
# Rejected for how the clip was made, not for the moment: says nothing about taste.
EDIT_REASONS = ("cut starts or ends wrong", "duplicate of another clip", "bad layout or video")
WEIGHT, MOST = 70, 20   # points per 100% difference in approval, and the most taste can move a score
EXPLORE = 8             # one in this many moments is judged without the learned taste, to keep testing it


def taste_file(cfg: Config) -> Path:
    """data/taste.json, what has been learned so far."""
    return cfg.path("taste.json")


def load(cfg: Config) -> dict:
    """What has been learned, or empty when there is nothing yet."""
    try:
        return {"facts": {}, "rules": {}, "history": [], **json.loads(taste_file(cfg).read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return {"facts": {}, "rules": {}, "history": []}


def save(cfg: Config, data: dict) -> None:
    """Write through a second file, so a crash cannot leave half of it."""
    path = taste_file(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def decided(db: Database) -> list[dict]:
    """Clips the owner watched and judged, newest first. Clips from before the
    editor could see have no description and are left out."""
    return db.query("SELECT * FROM clips WHERE kind = 'short' AND approval_status IN ('approved', 'rejected') "
                    "AND COALESCE(what_happens, '') != '' ORDER BY id DESC")


async def tag(cfg: Config, db: Database, what_happens: str, said: str, video: Path, start: float, end: float,
              *, cache_dir: Path | None = None) -> dict:
    """Three tags for one clip, from its words and three frames. {} when that fails."""
    folder = video.with_name(video.stem + "_tag")
    try:
        frames = await asyncio.to_thread(ff.grab_frames, video, [start + (end - start) * f for f in (0.2, 0.5, 0.8)], folder)
        picture = base64.b64encode(ai.contact_sheet(frames)[0]).decode("ascii")
        ctx = SimpleNamespace(cache_dir=cache_dir, usage={"input": 0, "output": 0, "cost": 0.0, "cached": 0, "calls": 0})
        reply = await ai._complete(ctx, cfg, db, dict(
            model=await ai.resolve_model(cfg), temperature=0, max_tokens=80, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": ai._template("tag_system.txt")},
                      {"role": "user", "content": [
                          {"type": "text", "text": f"What happens: {what_happens}\nSaid: {said or '(nothing)'}"},
                          {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{picture}"}}]}],
            extra_body={"thinking": {"type": "disabled"}}), 40.0)
        raw = ai._json_object(reply)
        return {k: raw[k] for k, allowed in TAGS.items() if raw.get(k) in allowed}
    except Exception as exc:
        log.warning("could not tag a clip: %s", exc)
        return {}
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def tally(clips: list[dict], facts: dict) -> dict:
    """How often the owner approves each tag: {"carried_by=words": [approved, total], ...}."""
    out: dict[str, list[int]] = {"all": [0, 0]}
    for c in clips:
        for key in ["all"] + [f"{k}={v}" for k, v in (facts.get(str(c["id"]), {}).get("tags") or {}).items()]:
            row = out.setdefault(key, [0, 0])
            row[0] += c["approval_status"] == "approved"
            row[1] += 1
    return out


def adjustment(tags: dict, counts: dict) -> tuple[float, str]:
    """Points to add for these tags, and why. A tag seen fewer than twice says
    nothing, and small counts are pulled toward the average."""
    yes, n = counts.get("all", [0, 0])
    if min(yes, n - yes) < MIN_EACH:
        return 0.0, ""
    base = (yes + 1) / (n + 2)
    moves = []
    for k, v in tags.items():
        a, seen = counts.get(f"{k}={v}", [0, 0])
        moves.append(((a + 1) / (seen + 2) - base if seen >= 2 else 0.0, f"{k.replace('_', ' ')}: {v} (approved {a} of {seen})"))
    if not moves:
        return 0.0, ""
    points = max(-MOST, min(MOST, WEIGHT * sum(m for m, _ in moves) / len(moves)))
    return round(points, 1), (min if points < 0 else max)(moves)[1]


def about_taste(clips: list[dict]) -> list[dict]:
    """Leave out clips rejected for how they were made. They say nothing about which moments you like."""
    return [c for c in clips if c["approval_status"] == "approved" or c.get("reject_reason") not in EDIT_REASONS]


def why_rejected(clip: dict) -> str:
    """The reason the owner picked, then their own words when they gave any."""
    reason, note = clip.get("reject_reason") or "", clip.get("reject_note") or ""
    return f'{reason}; in their words: "{note}"' if reason and note else f'"{note}"' if note else reason


def facts_of(clip: dict) -> dict:
    """What the words tell, for free. `tags` is filled in by learn()."""
    start, end = clip["start_s"], clip["end_s"]
    said = [w["w"] for w in clip.get("transcript") or [] if start - 0.1 <= w["start"] <= end]
    return {"tags": {}, "seconds": round(end - start), "words_per_s": round(len(said) / max(1.0, end - start), 1),
            "said": " ".join(said)[:500]}


def describe(clip: dict, facts: dict, *, blind: bool = False) -> str:
    """`blind` leaves out what the owner decided and why."""
    liked = clip["approval_status"] == "approved"
    why = f" Owner's reason: {why_rejected(clip)}." if not blind and not liked and why_rejected(clip) else ""
    mark = "" if blind else " APPROVED" if liked else " REJECTED"
    return (f"C{clip['id']}{mark} | {clip['streamer']} | {clip['clip_type'] or 'other'} | "
            f"streamer on camera: {facts['tags'].get('on_camera', 'unknown')} | {facts['seconds']} s | {facts['words_per_s']} words per second\n"
            f"  What happens: {clip['what_happens']}{why}\n  Said: {facts['said'] or '(nothing)'}")


def checked(rules: list, fits: dict, right: set[str], wrong: set[str]) -> list[dict]:
    """Only rules the owner's real choices support. `fits` maps a rule to the
    clips it is true of, found without knowing what the owner decided. A rule
    must also be truer of its own group: one that fits every clip says nothing."""
    out = []
    for rule in rules:
        found = {str(c) for c in fits.get(rule) or []}
        support, against = len(found & right), len(found & wrong)
        if support >= 2 and support / len(right) >= 2 * against / max(1, len(wrong)):
            out.append({"rule": rule, "support": support, "against": against})
    return sorted(out, key=lambda r: r["against"] / max(1, len(wrong)) - r["support"] / len(right))[:4]


def _rules(raw: object) -> list[str]:
    """The rules in the AI's answer, without doubles, at most six."""
    found = [" ".join(str(r.get("rule") or "").split())[:240] for r in raw if isinstance(r, dict)] if isinstance(raw, list) else []
    return [r for r in dict.fromkeys(found) if r][:6]


async def study(cfg: Config, db: Database, clips: list[dict], facts: dict, *, cache_dir: Path | None = None) -> dict:
    """The rules behind these choices: one AI call to write them, one to check them."""
    groups = [[c for c in clips if c["approval_status"] == s][:MAX_EACH] for s in ("approved", "rejected")]
    liked, turned_down = ({f"C{c['id']}" for c in g} for g in groups)
    text = "\n".join(describe(c, facts[str(c["id"])]) for g in groups for c in g)
    good = db.query("SELECT id, what_happens FROM test_moments WHERE split = 'tune' AND label = 'good' "
                    "AND COALESCE(what_happens, '') != '' ORDER BY id")
    if good:
        text += "\n\nOlder moments marked good (cross-check only):\n" + "\n".join(f"G{g['id']}: {g['what_happens']}" for g in good)

    async def ask(template: str, content: str) -> dict:
        """One question to the AI about your choices."""
        ctx = SimpleNamespace(cache_dir=cache_dir, usage={"input": 0, "output": 0, "cost": 0.0, "cached": 0, "calls": 0})
        return ai._json_object(await ai._complete(ctx, cfg, db, dict(
            model=await ai.resolve_model(cfg), temperature=0, max_tokens=1500, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": ai._template(template)}, {"role": "user", "content": content}],
            extra_body={"thinking": {"type": "disabled"}}), 60.0))

    raw = await ask("taste_system.txt", text)
    wants, avoids = _rules(raw.get("wants")), _rules(raw.get("avoids"))
    if not wants and not avoids:
        return {"wants": [], "avoids": []}
    # The AI is generous about its own rules, so a second call matches them to
    # the clips blind (by id, not by group) and code does the counting.
    names = {f"R{n}": rule for n, rule in enumerate(dict.fromkeys(wants + avoids), 1)}
    shown = sorted((c for g in groups for c in g), key=lambda c: c["id"])
    answer = await ask("fit_system.txt", "\n".join(f"{k}: {v}" for k, v in names.items()) + "\n\n"
                       + "\n".join(describe(c, facts[str(c["id"])], blind=True) for c in shown))
    fits = {rule: answer.get(k) if isinstance(answer.get(k), list) else [] for k, rule in names.items()}
    return {"wants": checked(wants, fits, liked, turned_down), "avoids": checked(avoids, fits, turned_down, liked)}


_busy = False


async def learn(cfg: Config, db: Database, *, force: bool = False) -> bool:
    """Update the rules when enough new decisions came in. Never raises: a
    failed update keeps the old rules, and the next decision tries again."""
    global _busy
    while _busy:                    # two quick taps: the second waits, then sees both
        await asyncio.sleep(0.2)
    _busy = True
    try:
        clips, data = about_taste(decided(db)), load(cfg)
        new = [c for c in clips if str(c["id"]) not in data["facts"]]
        for c in new:
            fact = data["facts"][str(c["id"])] = facts_of(c)
            video = Path(c.get("snapshot_path") or "")
            if video.is_file() and cfg.env.get("DEEPSEEK_API_KEY"):
                fact["tags"] = await tag(cfg, db, c["what_happens"], fact["said"], video, c["start_s"], c["end_s"])
        counts = tally(clips, data["facts"])
        if new or counts != data.get("counts"):
            data["counts"] = counts         # every tap counts at once; the rules wait for a few
            save(cfg, data)
        yes = sum(c["approval_status"] == "approved" for c in clips)
        if min(yes, len(clips) - yes) < MIN_EACH or not cfg.env.get("DEEPSEEK_API_KEY"):
            return False
        # What the owner took the time to write is used at once.
        noted = [f"{c['id']}:{c['reject_note']}" for c in clips if c.get("reject_note")]
        if not force and len(clips) - data.get("learned_from", 0) < LEARN_EVERY and set(noted) <= set(data.get("noted", [])):
            return False
        rules = await study(cfg, db, clips, data["facts"])
        if not rules["wants"] and not rules["avoids"]:
            log.warning("no rule held up against your choices; keeping the old ones")
            return False
        data.update(rules=rules, noted=noted, learned_from=len(clips), learned_at=time.time())
        data["history"] = (data["history"] + [{"at": time.time(), "clips": len(clips), "approved": yes, **rules}])[-50:]
        save(cfg, data)
        log.info("learned from %d decisions: %s", len(clips),
                 " | ".join([f"+ {r['rule']}" for r in rules["wants"]] + [f"- {r['rule']}" for r in rules["avoids"]]))
        return True
    except Exception as exc:
        log.warning("could not learn from the latest choices: %s", exc)
        return False
    finally:
        _busy = False


def notes(rules: dict) -> list[str]:
    """The rules as prompt lines."""
    return [f"{word}: {r['rule']} (true of {r['support']} of their clips, {r['against']} against)"
            for key, word in (("wants", "WANTS"), ("avoids", "AVOIDS")) for r in rules.get(key) or []]


def progress(cfg: Config, db: Database, last: int = 20) -> dict:
    """The honest score: how many of the clips it made did the owner approve?"""
    clips = decided(db)

    def share(group: list[dict]) -> dict:
        return {"approved": sum(c["approval_status"] == "approved" for c in group), "of": len(group)}
    data = load(cfg)
    return {"recent": share(clips[:last]), "before": share(clips[last:2 * last]), "rules": data["rules"],
            "counts": data.get("counts", {}),
            "learned_from": data.get("learned_from", 0)}
