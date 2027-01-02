"""Builds a 61 to 90 second cut by joining several short clips.

Why: TikTok's Creator Rewards only pays on videos of a minute or more, and
most single moments are shorter. A long cut joins a streamer's best moments
of the day under one running title, e.g. "4 times Kai Cenat lost it in GTA 6".
"""
from __future__ import annotations

import time
from pathlib import Path

from ..config import SHORT_NAMES, Config
from ..db import Database
from ..util import ffmpeg as ff
from ..util.log import get_logger
from .captions import _escape, ass_time
from .render import make_preview

log = get_logger("render.longcut")
MIN_LEN, MAX_LEN = 61.0, 90.0


def pick_clips(clips: list[dict], min_len: float = MIN_LEN, max_len: float = MAX_LEN) -> list[dict]:
    """Choose clips, best score first, until the total is at least `min_len`
    without passing `max_len`. Returns [] when there is not enough footage.
    The result is put back in time order so the cut follows the stream."""
    chosen: list[dict] = []
    total = 0.0
    for clip in sorted(clips, key=lambda c: -c["score"]):
        length = clip["end_s"] - clip["start_s"]
        if total + length > max_len:
            continue
        chosen.append(clip)
        total += length
        if total >= min_len:
            return sorted(chosen, key=lambda c: c["moment_ts"] or 0)
    return []


def category_label(category: str) -> str:
    """The short name of a game, or its full name."""
    return SHORT_NAMES.get((category or "").lower(), category or "")


def longcut_title(streamer: str, count: int, category: str) -> str:
    """The title of a joined video."""
    label = category_label(category)
    return f"{count} times {streamer} lost it" + (f" in {label}" if label else "")


def _title_ass(title: str, total: float, starts: list[float], font: str) -> str:
    """A running title across the top, plus a "2/4" counter per part."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Run,{font},44,&H00000000,&H00000000,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,3,12,0,5,60,160,0,1
Style: Num,{font},54,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,5,2,5,60,160,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [f"Dialogue: 3,{ass_time(0)},{ass_time(total)},Run,,0,0,0,,{{\\pos(470,140)}}{_escape(title.upper())}"]
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else total
        lines.append(f"Dialogue: 3,{ass_time(start)},{ass_time(min(start + 2.0, end))},Num,,0,0,0,,"
                     f"{{\\pos(120,260)\\fad(0,300)}}{i + 1}/{len(starts)}")
    return header + "\n".join(lines) + "\n"


def render_longcut(files: list[Path], title: str, out_path: Path, cfg: Config) -> Path:
    """Join already-rendered vertical clips into one file with the running title.
    Inputs can differ in frame rate, so everything is re-encoded to one format."""
    r = cfg.settings.render
    out_path.parent.mkdir(parents=True, exist_ok=True)
    infos = [ff.probe(f) for f in files]
    fps = min(max(i["fps"] for i in infos), float(r.max_fps))
    starts, total = [], 0.0
    for info in infos:
        starts.append(total)
        total += info["duration"]
    ass_name = out_path.stem + ".ass"
    (out_path.parent / ass_name).write_text(_title_ass(title, total, starts, r.caption_font), encoding="utf-8")

    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for f in files:
        args += ["-i", str(Path(f).resolve())]
    parts = []
    for i in range(len(files)):
        parts.append(f"[{i}:v]scale={r.width}:{r.height},fps={fps:.3f},setsar=1,format=yuv420p[v{i}];"
                     f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo[a{i}];")
    joined = "".join(f"[v{i}][a{i}]" for i in range(len(files)))
    graph = "".join(parts) + f"{joined}concat=n={len(files)}:v=1:a=1[vc][a];[vc]subtitles={ass_name}[v]"
    args += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]",
             *ff.video_encoder_args(r.encoder, r.cq), "-c:a", "aac", "-b:a", "160k",
             "-movflags", "+faststart", out_path.name]
    ff.run(args, cwd=out_path.parent, timeout=600)
    return out_path


def build_longcut(streamer: str, cfg: Config, db: Database, hours: float = 24) -> dict | None:
    """Make a long cut from a streamer's recent clips. Uses approved clips
    first, then pending ones. Returns the new clip row, or None if there is
    under 61 seconds of usable footage."""
    since = time.time() - hours * 3600
    rows = db.query(
        "SELECT * FROM clips WHERE lower(streamer) = lower(?) AND created_at > ? AND kind = 'short' "
        "AND approval_status IN ('approved', 'pending') ORDER BY score DESC", (streamer, since))
    rows = [r for r in rows if Path(r["file_path"]).exists()]
    approved = [r for r in rows if r["approval_status"] == "approved"]
    chosen = pick_clips(approved) or pick_clips(rows)
    if not chosen:
        return None
    title = longcut_title(chosen[0]["streamer"], len(chosen), chosen[0]["category"] or "")
    out = cfg.path("clips", f"longcut_{chosen[0]['handle'].lower()}_{int(time.time())}", "clip.mp4")
    render_longcut([Path(c["file_path"]) for c in chosen], title, out, cfg)
    preview = make_preview(out, out.with_name("clip_preview.mp4"), cfg.settings.render)
    tags: list[str] = []
    for c in chosen:
        tags += [t for t in (c.get("hashtags") or []) if t not in tags]
    duration = ff.probe(out)["duration"]
    clip_id = db.insert(
        "clips", streamer=chosen[0]["streamer"], platform=chosen[0]["platform"], handle=chosen[0]["handle"],
        category=chosen[0]["category"], start_s=0.0, end_s=duration, layout="LONGCUT", file_path=str(out),
        preview_path=str(preview), score=sum(c["score"] for c in chosen) / len(chosen), clip_type="longcut",
        title=title, hook_text="", hashtags_json=tags[:5], kind="longcut",
        reason=f"long cut of clips {', '.join(str(c['id']) for c in chosen)}", quality_flags_json=[],
        moment_ts=time.time())
    log.info("long cut %d ready: %s (%.0fs)", clip_id, title, duration)
    return db.get("clips", clip_id)
