"""The labeled test set: which moments are in it, and how they are split.

Everything lives under data/testset (never committed). Moments come from
recorded folders, so the gate can be replayed on them, and are split by
channel: a channel is either for tuning or held back, never both.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..config import Config
from ..db import Database
from ..detect.gate import VIEWER_CLUSTER_S, parse_time
from ..old_videos.replay import Recording, SegmentSignals, load_folder, segment_times, simulate
from ..pipeline.process import MomentJob
from ..pipeline.taste import about_taste, decided
from ..util import ffmpeg as ff
from ..util.log import get_logger
from ..watch import LiveStatus

log = get_logger("measure.testset")
MIN_GAP_S = 60           # two moments closer than this are the same moment
LABELS = ("good", "bad", "skip")
ORIGINS = ("past_clip", "viewers", "detector")
KINDS = ("funny", "rage", "drama", "skill")


def home(cfg: Config) -> Path:
    """data/testset, where the test moments live."""
    return cfg.path("testset")


def recording_info(cfg: Config) -> dict[str, dict]:
    """recordings.json: folder name -> {path, streamer, handle, title, category, user_id}."""
    path = home(cfg) / "recordings.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_recording(name: str, info: dict, cfg: Config) -> Recording:
    """One recording, with its signals, viewer clips and chat."""
    status = LiveStatus(info["streamer"], "twitch", info["handle"], title=info.get("title") or "",
                        category=info.get("category") or "", user_id=info.get("user_id") or "")
    rec = load_folder(Path(info["path"]), status, home(cfg) / "signals")
    _add_extras(rec, name, cfg)
    return rec


def load_footage(name: str, info: dict, cfg: Config) -> Recording:
    """The recording without measured signals: enough to cut previews from."""
    files = segment_times(Path(info["path"]))
    rec = Recording(name, LiveStatus(info["streamer"], "twitch", info["handle"]),
                    [SegmentSignals(f.wall_start, f.wall_end, [], [], []) for f in files], files=files)
    _add_extras(rec, name, cfg)
    return rec


def _add_extras(rec: Recording, name: str, cfg: Config) -> None:
    """Add the viewer clips and chat that were fetched later, when there are any."""
    clips = home(cfg) / "viewer_clips" / f"{name}.json"
    if clips.exists():
        rec.viewer_clips = json.loads(clips.read_text(encoding="utf-8"))
    chat = home(cfg) / "chat" / f"{name}.jsonl"       # {"ts": unix time, "text": ..., "user": ...}
    if chat.exists():
        rows = [json.loads(line) for line in chat.read_text(encoding="utf-8").splitlines() if line.strip()]
        rec.chat = [(r["ts"], r["text"], r.get("user", "")) for r in rows]


def viewer_moments(rec: Recording) -> list[dict]:
    """Bursts of viewer clips, most viewed first."""
    clips = sorted((parse_time(c["created_at"]), int(c.get("view_count", 0))) for c in rec.viewer_clips)
    groups: list[list[tuple[float, int]]] = []
    for clip in clips:
        if groups and clip[0] <= groups[-1][0][0] + VIEWER_CLUSTER_S:
            groups[-1].append(clip)
        else:
            groups.append([clip])
    return [{"peak": g[0][0] - 6, "views": sum(v for _, v in g), "clips": len(g)} for g in groups]


def has_footage(rec: Recording, t0: float, t1: float) -> bool:
    """No hole in the recording between t0 and t1 (restarts leave gaps)."""
    reached = t0
    for seg in rec.segments:
        if seg.end > t0 and seg.start <= reached + 1:
            reached = max(reached, seg.end)
    return reached >= t1


def find_candidates(rec: Recording, cfg: Config, past: dict[str, list[float]]) -> list[dict]:
    """Moments worth labeling in one recording, tagged with where they came from.
    `past` holds peaks stored by the live run: {"past_clip": [...], "detector": [...]}."""
    out = [{"peak": p, "origin": origin, "views": 0, "rank": 0.0} for origin in past for p in past[origin]]
    out += [{"peak": m["peak"], "origin": "viewers", "views": m["views"], "rank": m["clips"] * 100 + m["views"]}
            for m in viewer_moments(rec)]
    c = cfg.settings.clip
    return [m for m in out if has_footage(rec, m["peak"] - c.pre_roll_s / 2, m["peak"] + c.post_roll_s)]


def choose(found: dict[str, list[dict]], channel_of: dict[str, str], total: int) -> list[dict]:
    """Take turns between origins and channels, best first, so no channel or
    source fills the set. Moments within MIN_GAP_S count once."""
    pools: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for name, moments in found.items():
        for m in moments:
            pools[m["origin"], channel_of[name]].append({**m, "recording": name})
    for pool in pools.values():
        pool.sort(key=lambda m: (-m["rank"], m["recording"], m["peak"]))
    chosen: list[dict] = []
    keys = sorted(pools, key=lambda k: (ORIGINS.index(k[0]), k[1]))
    while len(chosen) < total and any(pools.values()):
        for key in keys:
            while pools[key] and len(chosen) < total:
                m = pools[key].pop(0)
                if all(m["recording"] != o["recording"] or abs(m["peak"] - o["peak"]) >= MIN_GAP_S for o in chosen):
                    chosen.append(m)
                    break
    return chosen


def split_channels(counts: dict[str, int]) -> dict[str, str]:
    """About two thirds of the moments for tuning, whole channels only."""
    out, have = {}, {"tune": 0, "holdout": 0}
    for channel in sorted(counts, key=lambda c: (-counts[c], c)):
        side = "tune" if have["tune"] <= 2 * have["holdout"] else "holdout"
        out[channel] = side
        have[side] += counts[channel]
    return out


def build(cfg: Config, db: Database, total: int, past: dict[str, dict[str, list[float]]]) -> list[dict]:
    """Choose moments from every recording in recordings.json, make their
    previews and add them to the database. Refuses to touch an existing set,
    since rebuilding could change the split under labels already given."""
    if db.query("SELECT id FROM test_moments LIMIT 1"):
        raise ValueError("the test set already exists")
    info = recording_info(cfg)
    recs = {name: load_footage(name, item, cfg) for name, item in sorted(info.items())}
    channel_of = _channels(info)
    found = {name: find_candidates(rec, cfg, past.get(name, {})) for name, rec in recs.items()}
    chosen = choose(found, channel_of, total)
    counts: dict[str, int] = defaultdict(int)
    for m in chosen:
        counts[channel_of[m["recording"]]] += 1
    _store(cfg, db, chosen, recs, info, split_channels(counts))
    return chosen


def extend(cfg: Config, db: Database, names: list[str], total: int, split: str = "holdout") -> list[dict]:
    """Add moments from new recordings of channels the set does not have yet,
    all to one split. Half come from viewer clips and half from the detector,
    whatever the gate decided, in an order that says nothing about their strength."""
    info = {n: item for n, item in recording_info(cfg).items() if n in names}
    channel_of = _channels(info)
    known = {r["channel"] for r in db.query("SELECT DISTINCT channel FROM test_moments")}
    if missing := set(names) - set(info):
        raise ValueError(f"not in recordings.json: {sorted(missing)}")
    if both := known & set(channel_of.values()):
        raise ValueError(f"already in the test set: {sorted(both)}")
    recs = {name: load_recording(name, item, cfg) for name, item in sorted(info.items())}
    found = {}
    for name, rec in recs.items():
        peaks = sorted((float(d.trigger.peak_ts) for d in simulate(rec, cfg)[1]), key=lambda p: _shuffled(name, p))
        found[name] = find_candidates(rec, cfg, {"detector": peaks})
        for m in found[name]:
            if m["origin"] == "detector":
                m["rank"] = -_shuffled(name, m["peak"])
    chosen = choose(found, channel_of, total)
    _store(cfg, db, chosen, recs, info, dict.fromkeys(channel_of.values(), split))
    return chosen


def _channels(info: dict[str, dict]) -> dict[str, str]:
    """Which channel each recording is from. Channels, not moments, are split into tuning and held back."""
    return {name: item["handle"].lower() for name, item in info.items()}


def _shuffled(name: str, peak: float) -> float:
    """A repeatable random number for one moment."""
    return int(hashlib.sha256(f"{name}|{peak}".encode()).hexdigest()[:8], 16) / 2**32


def _store(cfg: Config, db: Database, chosen: list[dict], recs: dict[str, Recording], info: dict[str, dict],
           split: dict[str, str]) -> None:
    """Make the previews, then add the moments to the database."""
    folder = home(cfg) / "previews"
    folder.mkdir(parents=True, exist_ok=True)

    def preview(m: dict) -> tuple[Path, float]:
        """Make the preview of one moment. Returns the file and where its peak is."""
        # A hash, so neither the file name nor the order hints at the source.
        key = f"{m['recording']}|{m['peak']}".encode()
        out = folder / f"{hashlib.sha256(key).hexdigest()[:16]}.mp4"
        return out, make_preview(recs[m["recording"]], m["peak"], out, cfg)

    with ThreadPoolExecutor(2) as pool:
        previews = list(pool.map(preview, chosen))
    for m, (path, peak_s) in zip(chosen, previews):
        channel = info[m["recording"]]["handle"].lower()
        db.insert("test_moments", recording=m["recording"], channel=channel, streamer=info[m["recording"]]["streamer"],
                  peak_ts=m["peak"], origin=m["origin"], views=m["views"], split=split[channel],
                  preview_path=str(path), preview_peak_s=peak_s, show_order=int(path.stem[:8], 16) / 2**32)


def make_preview(rec: Recording, peak: float, out: Path, cfg: Config) -> float:
    """A small mp4 of the footage around a moment. Returns the peak's position in it."""
    c = cfg.settings.clip
    t0, t1 = peak - c.pre_roll_s, peak + c.post_roll_s
    raw = rec.cut(t0, t1, out.with_suffix(".raw.mp4"))
    if raw is None:
        raise ValueError(f"no footage at {peak} in {rec.name}")
    try:
        ff.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw), "-vf", "scale=-2:480,fps=30",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-threads", "3", "-c:a", "aac", "-b:a", "96k",
                "-movflags", "+faststart", str(out)], timeout=120)
    finally:
        raw.unlink(missing_ok=True)
    return max(0.0, peak - rec.footage_start(t0, t1))


# ---- the owner's own decisions ----------------------------------------------

def decided_folder(cfg: Config) -> Path:
    """Where the footage of clips you judged is kept."""
    return home(cfg) / "decided"


def keep_decided(cfg: Config, db: Database) -> int:
    """Save a small copy of the footage, and what the editor was told, for every
    clip the owner judged. Live footage is deleted after a day, and without it a
    change to the editor could never be tried on real decisions."""
    folder, new = decided_folder(cfg), 0
    for clip in decided(db):
        video, source = folder / f"{clip['id']}.mp4", Path(clip["snapshot_path"] or "")
        if video.exists() or not source.is_file():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        rows = db.query("SELECT * FROM candidates WHERE clip_id = ?", (clip["id"],))
        job = (rows[0].get("job") if rows else None) or _rebuilt_job(clip, rows[0] if rows else {}, source, cfg)
        # The editor sees stills 400 pixels wide, so 720p loses nothing it uses.
        tmp = video.with_suffix(".part.mp4")
        try:
            ff.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-vf", "scale=-2:720,fps=30",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "25", "-threads", "3", "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart", str(tmp)], timeout=180)
            (folder / f"{clip['id']}.json").write_text(json.dumps({**job, "words": clip.get("transcript") or []}), encoding="utf-8")
            tmp.replace(video)
            new += 1
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            log.warning("could not keep the footage of clip %d: %s", clip["id"], exc)
    return new


def _rebuilt_job(clip: dict, row: dict, source: Path, cfg: Config) -> dict:
    """For clips from before jobs were saved: chat and earlier speech are gone, and
    the peak is known to within a few seconds. Marked, so results can say so."""
    c, comp, ev = cfg.settings.clip, row.get("components") or {}, row.get("evidence") or {}
    spare = max(0.0, ff.probe(source)["duration"] - c.pre_roll_s - c.post_roll_s)
    return {**MomentJob(
        clip["streamer"], clip["platform"], clip["handle"], source, round(c.pre_roll_s + spare / 2, 1),
        category=clip["category"] or "", stream_title=row.get("stream_title") or "", hype_peak=row.get("hype_peak") or 0.0,
        chat_z=comp.get("chat_z", 0.0), audio_z=comp.get("audio_z", 0.0), motion_z=comp.get("motion_z", 0.0),
        moment_ts=clip["moment_ts"] or 0.0, signals=clip.get("signals") or [], signal_kinds=ev.get("kinds") or [],
        strong=bool(ev.get("strong"))).to_json(), "partial": True}


def decided_moments(cfg: Config, db: Database) -> list[dict]:
    """The clips the owner judged whose footage was kept, oldest first. Rejections
    for the cut or the layout are left out: they say nothing about the moment."""
    out = []
    for clip in reversed(about_taste(decided(db))):
        video = decided_folder(cfg) / f"{clip['id']}.mp4"
        if video.exists():
            data = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
            out.append({"clip": clip, "video": video, "job": data, "label": "good" if clip["approval_status"] == "approved" else "bad"})
    return out


def save_label(db: Database, cfg: Config, moment_id: int, label: str | None, kind: str = "", reason: str = "") -> None:
    """Store one label (None undoes it), and keep a plain-text copy outside the database."""
    db.update("test_moments", moment_id, label=label, kind=kind if label else None,
              reason=reason[:500] if label else None, labeled_at=time.time() if label else None)
    rows = db.query("SELECT recording, peak_ts, split, label, kind, reason FROM test_moments "
                    "WHERE label IS NOT NULL ORDER BY recording, peak_ts")
    path = home(cfg) / "labels.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)
