"""API clients for Twitch, Kick and YouTube live status.

Polling every 20 seconds is used instead of webhooks: it needs no public
server, and one Twitch call covers up to 100 channels.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time

import httpx

from ..util import ffmpeg as ff
from ..util.log import get_logger
from ..util.retry import with_retry
from . import LiveStatus, stream_url

log = get_logger("watch.platforms")
TIMEOUT = httpx.Timeout(15.0)


class TwitchClient:
    """Twitch Helix API with an app access token (client-credentials flow)."""

    def __init__(self, client_id: str, client_secret: str):
        self.client_id, self.client_secret = client_id, client_secret
        self._token = ""
        self._expires = 0.0
        self.http = httpx.AsyncClient(timeout=TIMEOUT)

    @property
    def configured(self) -> bool:
        """Are the keys in .env?"""
        return bool(self.client_id and self.client_secret)

    async def _auth(self) -> dict[str, str]:
        """The headers for a request, with a new token when the old one is about to end."""
        if time.time() > self._expires - 300:
            resp = await self.http.post("https://id.twitch.tv/oauth2/token", params={
                "client_id": self.client_id, "client_secret": self.client_secret,
                "grant_type": "client_credentials"})
            resp.raise_for_status()
            data = resp.json()
            self._token = data["access_token"]
            self._expires = time.time() + data.get("expires_in", 3600)
        return {"Authorization": f"Bearer {self._token}", "Client-Id": self.client_id}

    async def _get(self, path: str, params: list[tuple[str, str]]) -> dict:
        """Ask Twitch something, and try again when it fails."""
        async def call():
            resp = await self.http.get(f"https://api.twitch.tv/helix/{path}", params=params,
                                       headers=await self._auth())
            if resp.status_code == 401:
                self._expires = 0
            resp.raise_for_status()
            return resp.json()
        return await with_retry(call, what=f"twitch {path}", tries=3)

    async def clips(self, broadcaster_id: str, started_at: str, first: int = 100) -> list[dict]:
        """Clips viewers made on this channel since `started_at` (RFC 3339).
        Each has id, created_at, title, view_count, duration and vod_offset."""
        data = await self._get("clips", [("broadcaster_id", broadcaster_id), ("started_at", started_at),
                                         ("first", str(first))])
        return data.get("data", [])

    async def streams_by_login(self, logins: list[str]) -> dict[str, dict]:
        """Live streams among the given logins, keyed by lowercase login."""
        out: dict[str, dict] = {}
        for i in range(0, len(logins), 100):
            data = await self._get("streams", [("user_login", l) for l in logins[i:i + 100]] + [("first", "100")])
            for item in data.get("data", []):
                if item.get("type") == "live":
                    out[item["user_login"].lower()] = item
        return out

    async def game_id(self, name: str) -> str | None:
        """Twitch's number for a game."""
        data = await self._get("games", [("name", name)])
        items = data.get("data", [])
        return items[0]["id"] if items else None

    async def streams_by_game(self, game_id: str, languages: list[str], pages: int = 3) -> list[dict]:
        """Top live streams in a category, highest viewers first."""
        out: list[dict] = []
        cursor = None
        for _ in range(pages):
            params = [("game_id", game_id), ("first", "100")] + [("language", l) for l in languages]
            if cursor:
                params.append(("after", cursor))
            data = await self._get("streams", params)
            out.extend(i for i in data.get("data", []) if i.get("type") == "live")
            cursor = data.get("pagination", {}).get("cursor")
            if not cursor:
                break
        return out

    async def users(self, logins: list[str]) -> dict[str, dict]:
        """Look up channels by name. Names that do not exist are missing from the answer."""
        data = await self._get("users", [("login", l) for l in logins])
        return {u["login"].lower(): u for u in data.get("data", [])}


class KickClient:
    """Kick's official public API (api.kick.com/public/v1).

    EXPERIMENTAL: written from Kick's public API docs; not yet tested against the
    live service. If the response shape differs, fix `channel_status` here.
    """

    def __init__(self, client_id: str, client_secret: str):
        self.client_id, self.client_secret = client_id, client_secret
        self._token = ""
        self._expires = 0.0
        self.http = httpx.AsyncClient(timeout=TIMEOUT)

    @property
    def configured(self) -> bool:
        """Are the keys in .env?"""
        return bool(self.client_id and self.client_secret)

    async def _auth(self) -> dict[str, str]:
        """The headers for a request, with a new token when the old one is about to end."""
        if time.time() > self._expires - 300:
            resp = await self.http.post("https://id.kick.com/oauth/token", data={
                "client_id": self.client_id, "client_secret": self.client_secret,
                "grant_type": "client_credentials"})
            resp.raise_for_status()
            data = resp.json()
            self._token = data["access_token"]
            self._expires = time.time() + data.get("expires_in", 3600)
        return {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}

    async def channel_status(self, slugs: list[str]) -> dict[str, dict]:
        """Channel info keyed by slug, each with is_live, title, category, viewers."""
        async def call():
            resp = await self.http.get("https://api.kick.com/public/v1/channels",
                                       params=[("slug", s) for s in slugs], headers=await self._auth())
            resp.raise_for_status()
            return resp.json()
        data = await with_retry(call, what="kick channels", tries=3)
        out: dict[str, dict] = {}
        for item in data.get("data", []):
            stream = item.get("stream") or {}
            out[str(item.get("slug", "")).lower()] = {
                "is_live": bool(stream.get("is_live")),
                "title": item.get("stream_title") or "",
                "category": (item.get("category") or {}).get("name", ""),
                "viewers": int(stream.get("viewer_count") or 0),
                "broadcaster_user_id": item.get("broadcaster_user_id"),
            }
        return out


def _ytdlp_live_info(handle: str) -> dict | None:
    """Ask yt-dlp whether the channel's /live page is a live broadcast.
    Costs no YouTube API quota."""
    try:
        proc = subprocess.run(
            [ff.tool("yt-dlp"), "--dump-json", "--no-download", "--no-warnings", "--playlist-items", "1",
             stream_url("youtube", handle)],
            capture_output=True, text=True, timeout=45)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout.strip().splitlines()[0])
    except json.JSONDecodeError:
        return None


async def youtube_status(handle: str) -> dict:
    """Is this YouTube channel live? Asked through yt-dlp, which needs no key."""
    info = await asyncio.to_thread(_ytdlp_live_info, handle)
    if not info or not info.get("is_live"):
        return {"is_live": False}
    return {"is_live": True, "title": info.get("title", ""),
            "viewers": int(info.get("concurrent_view_count") or 0),
            "url": info.get("webpage_url") or stream_url("youtube", handle),
            "video_id": info.get("id", "")}


def status_from_twitch(item: dict, streamer: str | None = None, **kw) -> LiveStatus:
    """Twitch's answer as a `LiveStatus`."""
    return LiveStatus(
        streamer=streamer or item.get("user_name", item["user_login"]), platform="twitch",
        handle=item["user_login"], is_live=True, title=item.get("title", ""),
        category=item.get("game_name", ""), viewers=int(item.get("viewer_count", 0)),
        url=stream_url("twitch", item["user_login"]), language=item.get("language", ""),
        user_id=str(item.get("user_id", "")), started_at=item.get("started_at", ""), **kw)
