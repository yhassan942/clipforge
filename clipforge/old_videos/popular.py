"""Which parts of an old video did other people like most?

Two outside sources, both read-only: how often viewers replayed each part of a
YouTube video (yt-dlp's `heatmap`), and the clips Twitch viewers made from a VOD.
Views are not the owner's taste, so this only says where to look. The AI editor
still judges every moment, and these candidates carry the source "popular" so
they never mix with the numbers of the live streams.
"""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

from ..config import Config
from ..db import Database
from ..detect.detector import MomentTrigger
from ..pipeline.process import process_moment
from ..pipeline.rank import NotJudged
from ..util import ffmpeg as ff
from ..util.log import get_logger
from ..watch import LiveStatus
from .replay import load_video, simulate

log = get_logger("old_videos.popular")
APART_S = 60            # two peaks closer than this are one moment
LEAD_S, TAIL_S = 180, 45        # footage around a moment: the lead shows what is normal for this stream
VOD = re.compile(r"twitch\.tv/(?:videos|\w+/v(?:ideo)?)/(\d+)")


def seconds(text: str) -> float:
    """"1:02:30", "62:30" or "3750"."""
    parts = [float(p) for p in text.strip().split(":")]
    if not 1 <= len(parts) <= 3 or any(p < 0 for p in parts):
        raise ValueError(f"not a time: {text}")
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


def download(url: str, folder: Path, start: float | None = None, end: float | None = None) -> Path:
    """A video, or only the part between two times. A part starts at the nearest
    key frame, so it can be off by a few seconds."""
    folder.mkdir(parents=True, exist_ok=True)
    part = start is not None or end is not None
    name = f"%(id)s_{int(start or 0)}-{int(end) if end else 'end'}.%(ext)s" if part else "%(id)s.%(ext)s"
    args = [ff.tool("yt-dlp"), "-f", "best[height<=1080]/bv*[height<=1080]+ba", "--merge-output-format", "mp4", "--no-warnings",
            "--no-playlist", "-o", str(folder / name), "--print", "after_move:filepath"]
    if part:
        args += ["--download-sections", f"*{start or 0:.0f}-{f'{end:.0f}' if end else 'inf'}"]
    proc = subprocess.run([*args, "--", url], capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = proc.stdout.strip().splitlines()
    if proc.returncode or not lines:
        raise RuntimeError(proc.stderr.strip()[-400:] or "yt-dlp saved nothing")
    return Path(lines[-1])


def apart(peaks: list[dict], top: int) -> list[dict]:
    """The strongest peaks, none within APART_S of a stronger one, in time order."""
    out: list[dict] = []
    for p in sorted(peaks, key=lambda p: -p["strength"]):
        if len(out) < top and all(abs(p["at"] - o["at"]) >= APART_S for o in out):
            out.append(p)
    return sorted(out, key=lambda p: p["at"])


def heat_peaks(heatmap: list[dict]) -> list[dict]:
    """Parts replayed more than both neighbours. The opening is left out: everyone
    starts there, so it is always high."""
    out = []
    for before, here, after in zip(heatmap, heatmap[1:], heatmap[2:] + [{"value": 0}]):
        if here["value"] >= before["value"] and here["value"] > after["value"]:
            out.append({"at": (here["start_time"] + here["end_time"]) / 2, "strength": here["value"],
                        "why": f"viewers replayed this part a lot ({here['value']:.0%} of the video's most replayed part)"})
    return out


def clip_peaks(clips: list[dict], video_id: str) -> list[dict]:
    """Clips viewers made from this VOD, grouped by moment."""
    mine = sorted((c for c in clips if str(c.get("video_id")) == video_id and c.get("vod_offset") is not None),
                  key=lambda c: c["vod_offset"])
    groups: list[list[dict]] = []
    for c in mine:
        if groups and c["vod_offset"] - groups[-1][0]["vod_offset"] < APART_S:
            groups[-1].append(c)
        else:
            groups.append([c])
    out = []
    for g in groups:
        best, views = max(g, key=lambda c: c.get("view_count", 0)), sum(c.get("view_count", 0) for c in g)
        # A clip ends shortly after what it is about.
        out.append({"at": best["vod_offset"] + 0.7 * float(best.get("duration") or 0), "strength": views,
                    "why": f"{len(g)} viewer clip(s) of this moment, watched {views:,} times", "titles": [c["title"] for c in g if c.get("title")]})
    return out


async def find(url: str, cfg: Config, top: int = 5) -> list[dict]:
    """The most liked moments of a video: {"at", "strength", "why"}. Empty when nobody knows."""
    if vod := VOD.search(url):
        from ..watch.platforms import TwitchClient

        twitch = TwitchClient(cfg.env.get("TWITCH_CLIENT_ID", ""), cfg.env.get("TWITCH_CLIENT_SECRET", ""))
        if not twitch.configured:
            raise RuntimeError("Twitch keys are needed to read viewer clips (clipforge setup)")
        videos = (await twitch._get("videos", [("id", vod[1])])).get("data") or []
        if not videos:
            return []
        made = datetime.fromisoformat(videos[0]["created_at"].replace("Z", "+00:00"))
        until = min(made + timedelta(days=7), datetime.now(made.tzinfo))
        data = await twitch._get("clips", [("broadcaster_id", videos[0]["user_id"]), ("first", "100"),
                                           ("started_at", made.strftime("%Y-%m-%dT%H:%M:%SZ")), ("ended_at", until.strftime("%Y-%m-%dT%H:%M:%SZ"))])
        return apart(clip_peaks(data.get("data") or [], vod[1]), top)
    proc = await asyncio.to_thread(subprocess.run, [ff.tool("yt-dlp"), "-J", "--no-playlist", "--no-warnings", "--", url],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip()[-400:])
    return apart(heat_peaks(json.loads(proc.stdout).get("heatmap") or []), top)


async def clip_popular(url: str, moments: list[dict], cfg: Config, db: Database, *, streamer: str, category: str = "") -> list[dict]:
    """Download only the footage around each moment and let the editor judge it."""
    c, clips = cfg.settings.clip, []
    for i, m in enumerate(moments):
        start = max(0.0, m["at"] - LEAD_S)
        video = await asyncio.to_thread(download, url, cfg.path("vods"), start, m["at"] + TAIL_S)
        rec = await asyncio.to_thread(load_video, video, LiveStatus(streamer, "file", video.stem, category=category, title=""), [], cfg)
        gate, _ = simulate(rec, cfg, min_age_s=0)
        # The asked-for spot is a guess to within a few seconds: use the liveliest second near it.
        near = m["at"] - start
        window = [t for t in range(int(near) - 12, int(near) + 13) if 0 <= t < int(rec.end)]
        peak = max(window, key=lambda t: gate.engine.hype_history.get(t, 0.0), default=int(near))
        trigger = MomentTrigger(peak - 2, peak, peak + 2, float(gate.engine.hype_history.get(peak, 0.0)), reason="popular")
        ev = {**gate.evidence(float(peak), rec.end + gate.lag), "passed": True}
        ev.update(lines=[m["why"], *ev["lines"]], viewer_titles=m.get("titles", []))
        cid = db.insert("candidates", source="popular", **gate.candidate_fields(trigger, "passed", ev))
        t0 = max(0.0, peak - c.pre_roll_s)
        snap = await asyncio.to_thread(rec.cut, t0, peak + c.post_roll_s, cfg.path("snapshots", f"{video.stem}_{peak}.mp4"))
        job = gate.make_job(trigger, snap, t0, ev, candidate_id=cid)
        job.footage_ts, job.run, job.moment_ts = m["at"], url, time.time() + i
        try:
            if clip := await process_moment(job, cfg, db):
                clips.append(clip)
        except NotJudged as exc:
            log.warning("the moment at %.0fs was not judged: %s", m["at"], exc)
            db.update("candidates", cid, step="unjudged", reason=str(exc)[:500])
    return clips
