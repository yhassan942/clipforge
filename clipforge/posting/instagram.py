"""Posts clips as Instagram Reels with Meta's official publishing API.

EXPERIMENTAL: tested against a fake Instagram only, not yet with a real account.

Direct file upload needs the "Facebook Login" version of the API, so the
Instagram professional account must be linked to a Facebook Page.
Three steps: make a container, send the file into it, publish it once Instagram
has processed it. Nothing is visible before the last step, and Instagram has no
private option.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import httpx

from ..config import ROOT
from ..util.log import get_logger
from .bundle import Posted, PostError
from .youtube import save_token

log = get_logger("posting.instagram")
TOKEN = ROOT / "config" / "instagram.token.json"
VERSION = "v27.0"
GRAPH = f"https://graph.facebook.com/{VERSION}"
RUPLOAD = f"https://rupload.facebook.com/ig-api-upload/{VERSION}"
POLL_S, POLLS = 60, 5           # Meta asks for one check a minute, five at most
LOGIN_STEP = "Run `clipforge instagram-connect` on the PC. The waiting posts then continue by themselves."


def is_connected() -> bool:
    """Has the owner connected an account?"""
    return TOKEN.exists()


def can_check() -> bool:
    """`upload` already waits until Instagram has processed the video."""
    return False


def connect(app_id: str, app_secret: str, user_token: str, http: httpx.Client | None = None) -> str:
    """Turn a short login token into a lasting Page token and save it with the
    account's id. The app secret is used once and not kept. Returns the username."""
    http = http or httpx.Client(timeout=30)
    data = _json(http.post(f"{GRAPH}/oauth/access_token", data={
        "grant_type": "fb_exchange_token", "client_id": app_id, "client_secret": app_secret,
        "fb_exchange_token": user_token}))
    pages = _json(http.get(f"{GRAPH}/me/accounts",
                           params={"fields": "name,access_token,instagram_business_account{id,username}"},
                           headers={"Authorization": f"Bearer {data['access_token']}"})).get("data") or []
    linked = [p for p in pages if p.get("instagram_business_account")]
    if len(linked) != 1:
        raise PostError("stop", f"found {len(linked)} Facebook Pages with an Instagram account, need exactly 1",
                        "In the login window, allow only the Page linked to your Instagram professional account.")
    account = linked[0]["instagram_business_account"]
    save_token(TOKEN, json.dumps({"id": account["id"], "username": account.get("username", ""),
                                  "token": linked[0]["access_token"]}))
    return account.get("username", "")


def whoami(http: httpx.Client | None = None) -> str:
    """The connected account's name. Raises PostError when the login no longer works."""
    saved = json.loads(TOKEN.read_text(encoding="utf-8"))
    reply = (http or httpx.Client(timeout=10)).get(f"{GRAPH}/{saved['id']}", params={"fields": "username"},
                                                    headers={"Authorization": f"Bearer {saved['token']}"})
    return _json(reply).get("username", "")


def build_caption(caption: str) -> str:
    """Instagram takes 2,200 characters."""
    return caption[:2200]


def _json(reply: httpx.Response) -> dict:
    """The answer, or a PostError that says what went wrong. Never includes the token."""
    try:
        data = reply.json()
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    err = data.get("error")
    if reply.status_code < 400 and not err and "debug_info" not in data:
        return data
    err = err if isinstance(err, dict) else {}
    debug = data.get("debug_info") if isinstance(data.get("debug_info"), dict) else {}
    code, sub = err.get("code"), err.get("error_subcode")
    text = f"Instagram said {reply.status_code}: {err.get('message') or debug.get('message') or 'no details'}"
    if code in (102, 190) or reply.status_code == 401:
        raise PostError("login", "the Instagram login has expired", LOGIN_STEP)
    if code in (4, 9, 17, 32, 613) or sub == 2207042:
        raise PostError("wait", "Instagram's posting limit is used up",
                        "Nothing, waiting posts are kept and go out by themselves")
    if code in (10, 200):
        raise PostError("stop", text, "Connect again and allow every permission in the login window.")
    if err.get("is_transient") or debug.get("retriable") or code in (1, 2) or reply.status_code >= 500 \
            or reply.status_code == 429:
        raise PostError("retry", text)
    raise PostError("stop", text)


def upload(clip: dict, caption: str, *, privacy: str = "public", state: dict, save: Callable[[dict], None],
           check: Callable[[], None], http: httpx.Client | None = None,
           sleep: Callable[[float], None] = time.sleep) -> Posted:
    """Post one Reel. Blocking. Same contract as youtube.upload."""
    if http is None:
        with httpx.Client(timeout=httpx.Timeout(30, read=180, write=180)) as client:
            return upload(clip, caption, state=state, save=save, check=check, http=client, sleep=sleep)
    try:
        account = json.loads(TOKEN.read_text(encoding="utf-8"))
        me, token, username = account["id"], account["token"], account.get("username", "")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PostError("login", "the Instagram login file is missing or broken", LOGIN_STEP) from exc
    auth = {"Authorization": f"Bearer {token}"}
    try:
        # A container that never got its whole file is worthless, and was never visible: start again.
        if not state.get("sent"):
            check()
            box = _json(http.post(f"{GRAPH}/{me}/media", headers=auth, data={
                "media_type": "REELS", "upload_type": "resumable", "caption": build_caption(caption)}))["id"]
            path = Path(clip["file_path"])
            check()
            with path.open("rb") as video:
                _json(http.post(f"{RUPLOAD}/{box}", content=video, headers={
                    "Authorization": f"OAuth {token}", "offset": "0", "file_size": str(path.stat().st_size),
                    "Content-Length": str(path.stat().st_size)}))
            state = {"container": box, "sent": True}
            save(state)
        box = state["container"]
        for turn in range(POLLS):
            found = _json(http.get(f"{GRAPH}/{box}", headers=auth, params={"fields": "status_code,status"}))
            status = found.get("status_code")
            if status == "PUBLISHED":           # an earlier try got through, and only its answer was lost
                return Posted(f"https://www.instagram.com/{username}/", "", "public")
            if status == "FINISHED" and not state.get("last_part"):
                break                           # after a lost answer it may be publishing right now: only look
            if status in ("ERROR", "EXPIRED"):
                save({})
                raise PostError("retry", f"Instagram could not process the video ({found.get('status') or status})")
            if turn + 1 < POLLS:
                for _ in range(POLL_S):         # in small steps, so a pause works at once
                    check()
                    sleep(1)
        else:
            if state.get("last_part"):
                raise PostError("unsure", "Instagram was told to publish it but never confirmed")
            raise PostError("retry", "Instagram is still processing the video")
        check()
        save({**state, "last_part": True})      # from here on it may be up, whatever happens to us
        reply = http.post(f"{GRAPH}/{me}/media_publish", headers=auth, data={"creation_id": box})
        try:
            media = _json(reply)["id"]
        except PostError:
            # Instagram sometimes says no and publishes anyway, so ask before believing it.
            now = _json(http.get(f"{GRAPH}/{box}", headers=auth, params={"fields": "status_code"})).get("status_code")
            if now == "PUBLISHED":
                return Posted(f"https://www.instagram.com/{username}/", "", "public")
            if now == "FINISHED":
                save(state)                     # still waiting to be published, so it is not up
            raise
    except httpx.HTTPError as exc:
        raise PostError("retry", f"the connection to Instagram broke ({type(exc).__name__})") from exc
    except KeyError as exc:
        raise PostError("retry", "Instagram's answer was incomplete") from exc
    url = f"https://www.instagram.com/{username}/"
    try:
        url = _json(http.get(f"{GRAPH}/{media}", headers=auth, params={"fields": "permalink"})).get("permalink") or url
    except (PostError, httpx.HTTPError):
        pass                                    # it is up; only the exact link is missing
    log.info("posted to Instagram: %s", media)
    return Posted(url, media, "public")
