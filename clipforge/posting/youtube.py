"""Uploads clips to YouTube with the official Data API.

Google no longer forces uploads from unaudited API projects to private, so
`publish.youtube_privacy` decides who can see them.

An upload is a session with its own address. The address is saved before any
video is sent, so after a restart YouTube is asked how much it already has, or
whether the video is already finished, and the clip is never uploaded twice.

Two read-only questions need the `youtube.readonly` permission: did YouTube
accept the video once it was processed, and is a video whose upload was never
confirmed on the channel after all. A login from before that permission was
added still uploads; it only skips both questions.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import httpx

from ..config import ROOT
from ..util.log import get_logger
from .bundle import Posted, PostError

log = get_logger("posting.youtube")
READ_SCOPE = "https://www.googleapis.com/auth/youtube.readonly"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload", READ_SCOPE]
API = "https://www.googleapis.com/youtube/v3"
SECRETS = ROOT / "config" / "youtube_client_secret.json"
TOKEN = ROOT / "config" / "youtube.token.json"
START_URL = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"
CHUNK = 8 * 1024 * 1024         # YouTube wants a multiple of 256 KB
LOGIN_STEP = "Run `clipforge youtube-connect` on the PC. The waiting posts then continue by themselves."


def is_connected() -> bool:
    """Has the owner logged in?"""
    return TOKEN.exists()


def can_check() -> bool:
    """True when the login may also read, so an upload can be checked afterwards."""
    try:
        scopes = json.loads(TOKEN.read_text(encoding="utf-8")).get("scopes") or []
    except (OSError, ValueError, AttributeError):
        return False
    return READ_SCOPE in (scopes.split() if isinstance(scopes, str) else scopes)


def login_days() -> float | None:
    """Days since the owner logged in, when known."""
    try:
        at = json.loads(TOKEN.read_text(encoding="utf-8")).get("connected_at")
    except (OSError, ValueError, AttributeError):
        return None
    return (time.time() - at) / 86400 if at else None


def connect() -> None:
    """One-time browser login. Saves a refresh token next to the config."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not SECRETS.exists():
        raise FileNotFoundError(f"Put your OAuth client file at {SECRETS} (docs/INSTALL.md, YouTube upload).")
    flow = InstalledAppFlow.from_client_secrets_file(str(SECRETS), SCOPES)
    token = json.loads(flow.run_local_server(port=0).to_json())
    save_token(TOKEN, json.dumps({**token, "connected_at": time.time()}))


def save_token(path: Path, text: str) -> None:
    """Written in one step, so a crash cannot leave half a token behind."""
    tmp = path.with_name(path.name.replace(".token.json", ".new.token.json"))
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _access_token() -> str:
    """A working access token, renewed when the old one ran out."""
    from google.auth.exceptions import RefreshError, TransportError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    try:
        # With the permissions it was given: asking for more here would make Google refuse it.
        creds = Credentials.from_authorized_user_file(str(TOKEN))
        if not creds.valid:
            creds.refresh(Request())
            old = json.loads(TOKEN.read_text(encoding="utf-8"))
            save_token(TOKEN, json.dumps({**old, **json.loads(creds.to_json())}))       # keeps the login date
        return creds.token
    except TransportError as exc:
        raise PostError("retry", "could not reach Google to log in") from exc
    except (RefreshError, ValueError, OSError) as exc:
        if getattr(exc, "retryable", False):
            raise PostError("retry", "Google's login service is not answering") from exc
        raise PostError("login", "the YouTube login has expired", LOGIN_STEP) from exc


def build_metadata(clip: dict, caption: str, privacy: str) -> dict:
    """Title (max 100 characters), description and tags for one upload.
    YouTube refuses < and > in all of them."""
    def clean(text: str) -> str:
        """YouTube refuses < and > in titles and descriptions."""
        return text.replace("<", "").replace(">", "")
    tags = [clean(t.lstrip("#")) for t in (clip.get("hashtags") or [])]
    is_game = bool(clip.get("category")) and clip.get("category") not in ("Just Chatting", "IRL")
    return {
        "snippet": {"title": clean(clip["title"])[:100], "tags": tags,
                    "description": clean(caption).encode("utf-8")[:4900].decode("utf-8", "ignore"),
                    "categoryId": "20" if is_game else "24"},
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }


def _error(reply: httpx.Response) -> PostError:
    """Turn YouTube's answer into what went wrong and what to do about it."""
    try:
        err = reply.json()["error"]
        reason, message = (err.get("errors") or [{}])[0].get("reason", ""), str(err.get("message") or "")
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        reason, message = "", ""
    text = f"YouTube said {reply.status_code}: {message or reason or 'no details'}"
    if reason == "youtubeSignupRequired":       # also a 401, but logging in again does not help
        return PostError("stop", "that Google account has no YouTube channel",
                         "Create a channel on it at youtube.com, then retry the post.")
    if reply.status_code == 401:
        return PostError("login", "the YouTube login has expired", LOGIN_STEP)
    if reason in ("quotaExceeded", "uploadLimitExceeded", "dailyLimitExceeded"):
        return PostError("wait", f"YouTube's upload limit is used up ({reason})",
                         "Nothing, waiting posts are kept and go out by themselves")
    if reply.status_code in (408, 429) or reply.status_code >= 500 or "rateLimit" in reason:
        return PostError("retry", text)
    if reason in ("accessNotConfigured", "insufficientPermissions"):
        return PostError("stop", text, "Enable the YouTube Data API v3 in your Google Cloud project, then connect again.")
    return PostError("stop", text)


def upload(clip: dict, caption: str, *, privacy: str, state: dict, save: Callable[[dict], None],
           check: Callable[[], None], http: httpx.Client | None = None) -> Posted:
    """Upload one clip. Blocking. `state` is what an earlier, interrupted try
    saved through `save`; `check` raises when the owner paused or cancelled."""
    if http is None:
        with httpx.Client(timeout=httpx.Timeout(30, read=180, write=180)) as client:
            return upload(clip, caption, privacy=privacy, state=state, save=save, check=check, http=client)
    path = Path(clip["file_path"])
    size = path.stat().st_size
    auth = {"Authorization": f"Bearer {_access_token()}"}
    try:
        offset = 0
        if state.get("session") and state.get("size") != size and not state.get("last_part"):
            state = {}                      # the file was rendered again: that session is for the old one
        if state.get("session"):
            reply = http.put(state["session"], headers={**auth, "Content-Range": f"bytes */{state['size']}"})
            if reply.status_code in (404, 410):
                if state.get("last_part"):
                    # YouTube had the whole file and forgot the session: it may be up.
                    raise PostError("unsure", "YouTube got the whole video but never confirmed it")
                state = {}
            elif reply.status_code in (200, 201):
                return _posted(reply)
            elif reply.status_code == 308:
                offset = _received(reply)
            else:
                raise _error(reply)
        if not state.get("session"):
            check()
            reply = http.post(START_URL, json=build_metadata(clip, caption, privacy), headers={
                **auth, "X-Upload-Content-Length": str(size), "X-Upload-Content-Type": "video/mp4"})
            if reply.status_code != 200 or not reply.headers.get("location"):
                raise _error(reply)
            state = {"session": reply.headers["location"], "size": size}
            save(state)
        with path.open("rb") as video:
            while True:
                check()
                video.seek(offset)
                part = video.read(CHUNK)
                if not part:
                    raise PostError("retry", "YouTube has the whole file but has not confirmed it yet")
                if offset + len(part) >= size and not state.get("last_part"):
                    state = {**state, "last_part": True}
                    save(state)
                reply = http.put(state["session"], content=part, headers={
                    **auth, "Content-Range": f"bytes {offset}-{offset + len(part) - 1}/{size}"})
                if reply.status_code in (200, 201):
                    return _posted(reply)
                if reply.status_code != 308:
                    raise _error(reply)
                received = _received(reply)
                if received <= offset:
                    raise PostError("retry", "YouTube did not take the next part of the video")
                offset = received
    except httpx.HTTPError as exc:
        raise PostError("retry", f"the connection to YouTube broke ({type(exc).__name__})") from exc


# What YouTube says about a video it did not keep, in plain words.
REFUSED = {"duplicate": "it is a duplicate of another video", "length": "it is too long",
           "claim": "of a copyright claim", "copyright": "of copyright", "inappropriate": "it breaks the content rules",
           "termsOfUse": "it breaks the terms of use", "uploaderAccountClosed": "the account is closed",
           "uploaderAccountSuspended": "the account is suspended", "codec": "it cannot read the video format",
           "conversion": "it could not convert the video", "emptyFile": "the file was empty",
           "invalidFile": "the file is not a video", "tooSmall": "the file is too small",
           "uploadAborted": "the upload was cut off", "trademark": "of a trademark"}


def _read(what: str, params: dict, http: httpx.Client | None) -> list[dict]:
    """One read-only question. Asking twice can never post anything."""
    try:
        reply = (http or httpx).get(f"{API}/{what}", params=params, timeout=30,
                                    headers={"Authorization": f"Bearer {_access_token()}"})
    except httpx.HTTPError as exc:
        raise PostError("retry", f"the connection to YouTube broke ({type(exc).__name__})") from exc
    if reply.status_code != 200:
        raise _error(reply)
    try:
        return reply.json().get("items") or []
    except (ValueError, AttributeError) as exc:
        raise PostError("retry", "YouTube's answer could not be read") from exc


def check(video_id: str, http: httpx.Client | None = None) -> tuple[str, str]:
    """("processing" | "ok" | "refused", why) for a video that was uploaded."""
    items = _read("videos", {"part": "status,processingDetails", "id": video_id}, http)
    if not items:
        return "refused", "it is no longer on the channel"
    status = items[0].get("status") or {}
    if status.get("uploadStatus") in ("rejected", "failed", "deleted"):
        why = status.get("rejectionReason") or status.get("failureReason") or status["uploadStatus"]
        return "refused", REFUSED.get(why, why)
    working = (items[0].get("processingDetails") or {}).get("processingStatus") == "processing"
    if status.get("uploadStatus") == "processed" or not working:
        return "ok", ""
    return "processing", ""


def find(clip: dict, since: float, http: httpx.Client | None = None) -> str:
    """The id of a video with this clip's title, put on the channel after `since`, or ""."""
    mine = _read("channels", {"part": "contentDetails", "mine": "true"}, http)
    if not mine:
        return ""
    title = " ".join(build_metadata(clip, "", "private")["snippet"]["title"].split())
    for item in _read("playlistItems", {"part": "snippet", "maxResults": "50",
                                        "playlistId": mine[0]["contentDetails"]["relatedPlaylists"]["uploads"]}, http):
        shown = item.get("snippet") or {}
        try:
            at = datetime.fromisoformat(str(shown.get("publishedAt")).replace("Z", "+00:00")).timestamp()
        except ValueError:
            continue
        if at >= since - 60 and " ".join(str(shown.get("title")).split()) == title:
            return (shown.get("resourceId") or {}).get("videoId", "")
    return ""


def _received(reply: httpx.Response) -> int:
    """How many bytes YouTube has: "bytes=0-999" means 1000."""
    last = reply.headers.get("range", "").rpartition("-")[2]
    return int(last) + 1 if last.isdigit() else 0


def _posted(reply: httpx.Response) -> Posted:
    """Read the address of the finished video from YouTube's answer."""
    data = reply.json()
    log.info("uploaded to YouTube: %s", data["id"])
    return Posted(link(data["id"]), data["id"],
                  (data.get("status") or {}).get("privacyStatus", ""))


def link(video_id: str) -> str:
    """The public address of a video."""
    return f"https://www.youtube.com/shorts/{video_id}"


def studio_link(url: str) -> str:
    """Where the owner can edit, publish or delete the video."""
    return f"https://studio.youtube.com/video/{url.rstrip('/').rpartition('/')[2]}/edit"
