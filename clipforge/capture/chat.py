"""Reads live chat. Chat is the strongest real-time sign of a big moment.

Each reader calls `on_message(ts, user, text)` for every message and
reconnects by itself. Reading is anonymous and read-only.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
from typing import Callable

import httpx
import websockets

from ..util.log import get_logger

log = get_logger("capture.chat")
OnMessage = Callable[[float, str, str], None]

_PRIVMSG = re.compile(r"^(?:@(?P<tags>\S+) )?:(?P<user>[^!\s]+)!\S+ PRIVMSG #\S+ :(?P<text>.*)$")


def parse_twitch_line(line: str) -> tuple[float, str, str] | None:
    """Parse one IRC line. Returns (timestamp, user, text) for chat messages, else None."""
    match = _PRIVMSG.match(line.rstrip("\r\n"))
    if not match:
        return None
    ts = time.time()
    for tag in (match.group("tags") or "").split(";"):
        if tag.startswith("tmi-sent-ts="):
            try:
                ts = int(tag.split("=", 1)[1]) / 1000.0
            except ValueError:
                pass
    return ts, match.group("user"), match.group("text")


async def twitch_chat(channel: str, on_message: OnMessage) -> None:
    """Twitch chat over IRC WebSocket with an anonymous "justinfan" login."""
    backoff = 1.0
    while True:
        try:
            async with websockets.connect("wss://irc-ws.chat.twitch.tv:443", ping_interval=None) as ws:
                await ws.send("CAP REQ :twitch.tv/tags")
                await ws.send(f"NICK justinfan{random.randint(10000, 99999)}")
                await ws.send(f"JOIN #{channel.lower()}")
                backoff = 1.0
                async for raw in ws:
                    for line in str(raw).split("\r\n"):
                        if line.startswith("PING"):
                            await ws.send("PONG :tmi.twitch.tv")
                            continue
                        parsed = parse_twitch_line(line)
                        if parsed:
                            on_message(*parsed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("twitch chat %s disconnected: %s", channel, exc)
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 30)


# UNOFFICIAL: Kick's public chat runs on Pusher. This app key and the channel
# lookup endpoint are not part of Kick's documented API and can change or be
# blocked. If this fails, the session keeps running on audio and motion alone.
# EXPERIMENTAL: not yet tested against the live site.
KICK_PUSHER_URL = ("wss://ws-us2.pusher.com/app/32cbd69e4b950bf97679"
                   "?protocol=7&client=js&version=8.4.0&flash=false")


async def _kick_chatroom_id(slug: str) -> int | None:
    """Kick's chat is addressed by a number, so look it up from the channel name. None when Kick blocks the lookup."""
    async with httpx.AsyncClient(timeout=15, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}) as http:
        resp = await http.get(f"https://kick.com/api/v2/channels/{slug}")
        if resp.status_code != 200:
            return None
        return (resp.json().get("chatroom") or {}).get("id")


async def kick_chat(slug: str, on_message: OnMessage) -> None:
    """Read one Kick channel's chat for ever, connecting again after every drop."""
    backoff = 2.0
    while True:
        try:
            room = await _kick_chatroom_id(slug)
            if room is None:
                log.warning("kick chat for %s unavailable (channel lookup blocked); retrying later", slug)
                await asyncio.sleep(300)
                continue
            async with websockets.connect(KICK_PUSHER_URL) as ws:
                await ws.send(json.dumps({"event": "pusher:subscribe",
                                          "data": {"auth": "", "channel": f"chatrooms.{room}.v2"}}))
                backoff = 2.0
                async for raw in ws:
                    event = json.loads(raw)
                    if event.get("event") == "pusher:ping":
                        await ws.send(json.dumps({"event": "pusher:pong", "data": {}}))
                    elif event.get("event", "").endswith("ChatMessageEvent"):
                        data = json.loads(event.get("data") or "{}")
                        on_message(time.time(), (data.get("sender") or {}).get("username", ""),
                                   data.get("content", ""))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("kick chat %s disconnected: %s", slug, exc)
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 60)


async def youtube_chat(video_url: str, on_message: OnMessage) -> None:
    """YouTube live chat through the optional chat-downloader package.
    EXPERIMENTAL: depends on a third-party library that tracks YouTube's site."""
    try:
        from chat_downloader import ChatDownloader
    except ImportError:
        log.warning("chat-downloader is not installed; YouTube streams run without chat "
                    "(pip install chat-downloader)")
        return

    def pump() -> None:
        """Runs in a thread, because chat-downloader blocks."""
        chat = ChatDownloader().get_chat(video_url, message_types=["text_message"])
        for item in chat:
            text = item.get("message") or ""
            if text:
                on_message(time.time(), (item.get("author") or {}).get("name", ""), text)

    backoff = 5.0
    while True:
        try:
            await asyncio.to_thread(pump)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("youtube chat disconnected: %s", exc)
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 120)


def load_chat_file(path) -> list[tuple[float, str]]:
    """Load a saved chat log for VOD replay, as (seconds from start, text).

    Accepts TwitchDownloader JSON ({"comments": [...]}) or JSON lines of
    {"ts": seconds, "text": "..."}.
    """
    from pathlib import Path

    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    out: list[tuple[float, str]] = []
    try:
        data = json.loads(raw)
        for c in data.get("comments", []):
            out.append((float(c.get("content_offset_seconds", 0)), (c.get("message") or {}).get("body", "")))
    except json.JSONDecodeError:
        for line in raw.splitlines():
            if line.strip():
                item = json.loads(line)
                out.append((float(item["ts"]), str(item["text"])))
    return out
