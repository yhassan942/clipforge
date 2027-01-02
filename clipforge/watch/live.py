"""Checks the priority list and runs discovery, then decides which streams
get the limited recording slots."""
from __future__ import annotations

import math
import time

from ..config import Config, StreamerCfg
from ..util.log import get_logger
from . import LiveStatus, stream_url
from .platforms import KickClient, TwitchClient, status_from_twitch, youtube_status

log = get_logger("watch.live")


def category_allowed(streamer: StreamerCfg, category: str, title: str) -> bool:
    """A priority streamer is recorded only in the categories listed for them
    (empty list = anything). YouTube has no category, so match title keywords."""
    if streamer.categories and category:
        if category.lower() not in [c.lower() for c in streamer.categories]:
            return False
    if streamer.title_keywords and not category:
        return any(k.lower() in title.lower() for k in streamer.title_keywords)
    return True


def discovery_score(viewers: int, weight: float, breakout: bool) -> float:
    """Bigger streams score higher, on a log scale so a 200k stream does not
    drown out everything else. A stream growing fast gets double."""
    return math.log10(max(viewers, 10)) * weight * (2.0 if breakout else 1.0)


def pick_slots(priority_live: list[LiveStatus], candidates: list[LiveStatus], current: dict[str, float],
               *, max_channels: int, max_discovered: int, min_hold_s: float, now: float) -> list[LiveStatus]:
    """Choose which streams to record.

    1. Live priority streamers go first, best priority first.
    2. Remaining slots go to the best-scoring discovered streams.
    3. A discovered stream already being recorded keeps its slot for
       `min_hold_s` unless a newcomer scores at least 1.5x higher. Switching
       streams throws away the buffer, so it should not happen on small changes.

    `current` maps the keys of discovered streams being recorded to when they started.
    """
    chosen: list[LiveStatus] = []
    seen: set[str] = set()
    seen_streamers: set[str] = set()
    for status in sorted(priority_live, key=lambda s: (s.priority, -s.viewers)):
        # One platform per streamer: skip the second channel of a simulcast.
        if status.key in seen or status.streamer in seen_streamers or len(chosen) >= max_channels:
            continue
        chosen.append(status)
        seen.add(status.key)
        seen_streamers.add(status.streamer)

    free = min(max_discovered, max_channels - len(chosen))
    pool = [c for c in candidates if c.key not in seen]
    held = [c for c in pool if c.key in current and now - current[c.key] < min_hold_s]
    fresh = sorted([c for c in pool if c not in held], key=lambda c: -c.score)
    held.sort(key=lambda c: -c.score)

    picked: list[LiveStatus] = held[:free]
    for cand in fresh:
        if len(picked) < free:
            picked.append(cand)
            continue
        if not picked:
            break
        weakest = min(picked, key=lambda c: c.score)
        still_held = weakest.key in current and now - current[weakest.key] < min_hold_s
        if cand.score > weakest.score * (1.5 if still_held else 1.0):
            picked[picked.index(weakest)] = cand
    return chosen + picked


class LiveWatcher:
    """Knows who is live, from the watchlist and from discovery."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        env = cfg.env
        self.twitch = TwitchClient(env.get("TWITCH_CLIENT_ID", ""), env.get("TWITCH_CLIENT_SECRET", ""))
        self.kick = KickClient(env.get("KICK_CLIENT_ID", ""), env.get("KICK_CLIENT_SECRET", ""))
        self._game_ids: dict[str, str | None] = {}
        self._viewer_history: dict[str, list[tuple[float, int]]] = {}
        self._candidates: list[LiveStatus] = []
        self._last_discovery = 0.0
        self._last_youtube: dict[str, tuple[float, dict]] = {}

    async def priority_live(self) -> list[LiveStatus]:
        """Live status of every channel on the priority list."""
        out: list[LiveStatus] = []
        streamers = [s for s in self.cfg.watchlist if not s.blocked]
        by_platform: dict[str, list[tuple[StreamerCfg, str]]] = {"twitch": [], "kick": [], "youtube": []}
        for s in streamers:
            for ch in s.channels:
                by_platform.setdefault(ch.platform, []).append((s, ch.handle))

        if by_platform["twitch"] and self.twitch.configured:
            try:
                live = await self.twitch.streams_by_login([h for _, h in by_platform["twitch"]])
                for s, handle in by_platform["twitch"]:
                    item = live.get(handle.lower())
                    if item and category_allowed(s, item.get("game_name", ""), item.get("title", "")):
                        out.append(status_from_twitch(item, s.name, priority=s.priority, threshold=s.threshold))
            except Exception as exc:
                log.warning("twitch status check failed: %s", exc)

        if by_platform["kick"] and self.kick.configured:
            try:
                info = await self.kick.channel_status([h for _, h in by_platform["kick"]])
                for s, handle in by_platform["kick"]:
                    item = info.get(handle.lower())
                    if item and item["is_live"] and category_allowed(s, item["category"], item["title"]):
                        out.append(LiveStatus(s.name, "kick", handle, True, item["title"], item["category"],
                                              item["viewers"], stream_url("kick", handle), s.priority,
                                              threshold=s.threshold, extra=item))
            except Exception as exc:
                log.warning("kick status check failed: %s", exc)

        for s, handle in by_platform["youtube"]:
            # yt-dlp is slow, so each YouTube channel is checked every 45 seconds at most.
            cached = self._last_youtube.get(handle)
            if cached and time.time() - cached[0] < 45:
                item = cached[1]
            else:
                try:
                    item = await youtube_status(handle)
                except Exception as exc:
                    log.warning("youtube status check failed for %s: %s", handle, exc)
                    item = {"is_live": False}
                self._last_youtube[handle] = (time.time(), item)
            if item.get("is_live") and category_allowed(s, "", item.get("title", "")):
                out.append(LiveStatus(s.name, "youtube", handle, True, item.get("title", ""), "",
                                      item.get("viewers", 0), item.get("url", ""), s.priority,
                                      threshold=s.threshold, extra=item))
        return out

    async def discover(self) -> list[LiveStatus]:
        """Top live streams in each watched category (Twitch), refreshed every few minutes."""
        d = self.cfg.discovery
        if not d.enabled or not self.twitch.configured:
            return []
        if time.time() - self._last_discovery < d.refresh_minutes * 60:
            return self._candidates
        self._last_discovery = time.time()
        now = time.time()
        excluded = {h.lower() for h in d.exclude_handles}
        blocked = {ch.handle.lower() for s in self.cfg.watchlist if s.blocked for ch in s.channels}
        found: list[LiveStatus] = []
        for cat in d.categories:
            if "twitch" not in cat.platforms or cat.name in d.exclude_categories:
                continue
            try:
                if cat.name not in self._game_ids:
                    self._game_ids[cat.name] = await self.twitch.game_id(cat.name)
                game_id = self._game_ids[cat.name]
                if not game_id:
                    log.warning("twitch category %r not found (is the name exact?)", cat.name)
                    continue
                for item in await self.twitch.streams_by_game(game_id, d.languages):
                    login = item["user_login"].lower()
                    viewers = int(item.get("viewer_count", 0))
                    if login in excluded or login in blocked:
                        continue
                    history = self._viewer_history.setdefault(f"twitch:{login}", [])
                    history.append((now, viewers))
                    del history[:-12]
                    old = [v for t, v in history if now - t >= 600]
                    # Compare with the most recent reading that is at least 10 minutes old.
                    growth = (viewers - old[-1]) / max(old[-1], 1) * 100 if old else 0.0
                    breakout = (growth >= d.breakout["viewer_growth_pct_15min"]
                                and viewers >= d.breakout["min_viewers"])
                    if viewers < cat.min_viewers and not breakout:
                        continue
                    status = status_from_twitch(item, priority=3, discovered=True)
                    status.score = discovery_score(viewers, cat.weight, breakout)
                    status.extra = {"breakout": breakout, "growth_pct": round(growth, 1)}
                    found.append(status)
            except Exception as exc:
                log.warning("discovery failed for %s: %s", cat.name, exc)
        self._candidates = found
        log.info("discovery: %d candidate streams", len(found))
        return found
