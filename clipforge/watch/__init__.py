"""Finding out who is live: per-platform clients, the priority-list watcher and discovery."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LiveStatus:
    """One channel: is it live, and what is it streaming?"""

    streamer: str
    platform: str
    handle: str
    is_live: bool = False
    title: str = ""
    category: str = ""
    viewers: int = 0
    url: str = ""
    priority: int = 2
    discovered: bool = False
    threshold: float | None = None
    language: str = ""
    score: float = 0.0
    user_id: str = ""             # platform user id (Twitch: needed to read viewer clips)
    started_at: str = ""          # when the stream went live (RFC 3339)
    extra: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        """The name of this channel everywhere in the app, like "twitch:xqc"."""
        return f"{self.platform}:{self.handle.lower()}"


def stream_url(platform: str, handle: str) -> str:
    """The address of a channel's stream."""
    return {
        "twitch": f"https://www.twitch.tv/{handle}",
        "kick": f"https://kick.com/{handle}",
        "youtube": f"https://www.youtube.com/@{handle}/live",
    }[platform]
