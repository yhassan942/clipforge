"""Manual posting bundles: the finished file and a ready-to-paste caption.

After approval, the clip and its caption are saved to data/outbox and sent to
the owner in a Discord DM for the platforms ClipForge does not post to itself.
The uploaders (youtube.py, instagram.py) share the small types at the end.
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .util import ffmpeg as ff
from .util.log import get_logger

log = get_logger("publish")
PLATFORMS = ["youtube", "tiktok", "instagram", "facebook", "x"]
DISCORD_FILE_LIMIT_MB = 9.5


def build_caption(clip: dict, cfg: Config) -> str:
    """Title, hashtags and (when set for that streamer) a credit line."""
    tags = " ".join(clip.get("hashtags") or [])
    lines = [clip["title"], "", tags]
    for streamer in cfg.watchlist:
        if streamer.name == clip["streamer"] and streamer.credit_format:
            lines += ["", streamer.credit_format.format(name=streamer.name, handle=clip["handle"])]
    return "\n".join(lines).strip()


def phone_sized_copy(src: Path, out: Path, limit_mb: float = DISCORD_FILE_LIMIT_MB) -> Path:
    """Discord rejects big uploads, so make a full-resolution copy that fits.
    If the original already fits, it is used unchanged."""
    if src.stat().st_size <= limit_mb * 1_000_000:
        return src
    duration = max(ff.probe(src)["duration"], 1.0)
    video_kbps = max(600, int(limit_mb * 8000 * 0.93 / duration) - 128)
    ff.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
            "-c:v", "libx264", "-preset", "medium", "-b:v", f"{video_kbps}k",
            "-maxrate", f"{video_kbps}k", "-bufsize", f"{video_kbps * 2}k", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out)], timeout=240)
    return out


def make_bundle(clip: dict, cfg: Config) -> dict:
    """Write data/outbox/<id>_<title>/ with video.mp4 and caption.txt."""
    slug = re.sub(r"[^a-z0-9]+", "_", clip["title"].lower()).strip("_")[:50]
    folder = cfg.path("outbox", f"{clip['id']}_{slug}")
    folder.mkdir(parents=True, exist_ok=True)
    video = folder / "video.mp4"
    shutil.copy2(clip["file_path"], video)
    caption = build_caption(clip, cfg)
    (folder / "caption.txt").write_text(caption, encoding="utf-8")
    phone = phone_sized_copy(video, folder / "video_discord.mp4")
    log.info("bundle ready: %s", folder)
    return {"folder": folder, "video": video, "phone_video": phone, "caption": caption}


@dataclass
class Posted:
    """What a platform says about a finished upload."""
    url: str
    remote_id: str = ""
    privacy: str = ""


class PostError(Exception):
    """An upload that did not work, and what the owner can do about it.
    kind: "retry" (try again later), "wait" (a platform limit: try much later),
    "login" (connect the account again) or "stop" (trying again will not help)."""

    def __init__(self, kind: str, message: str, step: str = ""):
        super().__init__(message[:400])
        self.kind, self.step = kind, step


class Halted(Exception):
    """The owner paused posting, or cancelled this post, while it was uploading."""
