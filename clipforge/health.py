"""Do the accounts really work? Asked by `clipforge doctor`.

A key that is set can still be wrong or expired, so each service gets one
harmless read-only request. Nothing here prints a key, posts or costs money.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import httpx

from .config import Config
from .db import Database
from .posting import instagram, youtube
from .posting.bundle import PostError

Line = tuple[bool, str, str]            # fine or not, what was checked, how to fix it
TESTING_DAYS = 7        # a login lasts this long while the Google app is in Testing


def deepseek(cfg: Config) -> Line:
    """Does the key work, and how much money is left?"""
    fix = "check DEEPSEEK_API_KEY and the balance at platform.deepseek.com; moments are held until it works"
    reply = httpx.get("https://api.deepseek.com/user/balance", timeout=10,
                      headers={"Authorization": f"Bearer {cfg.env['DEEPSEEK_API_KEY']}"})
    if reply.status_code != 200:
        return False, f"DeepSeek refused the key ({reply.status_code})", fix
    data = reply.json()
    left = ", ".join(f"{b['total_balance']} {b['currency']}" for b in data.get("balance_infos") or [])
    return bool(data.get("is_available")), f"DeepSeek answers, balance {left or 'unknown'}", fix


def twitch(cfg: Config) -> Line:
    """Do the app keys work?"""
    reply = httpx.post("https://id.twitch.tv/oauth2/token", timeout=10, data={
        "client_id": cfg.env["TWITCH_CLIENT_ID"], "client_secret": cfg.env["TWITCH_CLIENT_SECRET"],
        "grant_type": "client_credentials"})
    ok = reply.status_code == 200
    return ok, "Twitch accepts the app keys" if ok else f"Twitch refused the app keys ({reply.status_code})", \
        "make a new secret at dev.twitch.tv and run: clipforge setup"


def discord(cfg: Config) -> Line:
    """Does the bot see the approval channel?"""
    reply = httpx.get(f"https://discord.com/api/v10/channels/{cfg.env['DISCORD_APPROVAL_CHANNEL_ID']}", timeout=10,
                      headers={"Authorization": f"Bot {cfg.env['DISCORD_BOT_TOKEN']}"})
    ok = reply.status_code == 200
    return ok, "Discord bot can see the approval channel" if ok else \
        f"Discord bot cannot see the approval channel ({reply.status_code})", "see docs/INSTALL.md (Discord)"


def youtube_login(cfg: Config) -> Line:
    """Does the login work, how old is it, and may it check uploads?"""
    if not youtube.is_connected():
        return False, "YouTube not connected", "run: clipforge youtube-connect  (without it, post by hand)"
    try:
        youtube._access_token()
    except PostError as exc:
        return False, f"YouTube: {exc}", exc.step or "run: clipforge youtube-connect"
    days = youtube.login_days()
    age = "" if days is None else f", logged in {days:.0f} day(s) ago"
    if not youtube.can_check():
        return False, f"YouTube login works{age}, but it may only upload, not check the result", \
            "run: clipforge youtube-connect  (asks for the read permission too)"
    if days is not None and days > TESTING_DAYS - 2:
        return False, f"YouTube login works{age}, and ends after {TESTING_DAYS} while the Google app is in Testing", \
            "run: clipforge youtube-connect"
    return True, f"YouTube login works{age}", ""


def instagram_login(cfg: Config) -> Line:
    """Does the login work?"""
    if not instagram.is_connected():
        return False, "Instagram not connected", "see docs/INSTALL.md (Instagram Reels)  (without it, post by hand)"
    try:
        return True, f"Instagram login works (@{instagram.whoami()})", ""
    except PostError as exc:
        return False, f"Instagram: {exc}", exc.step or "run: clipforge instagram-connect"


def accounts(cfg: Config) -> list[Line]:
    """One line for each service that is set up, asked at the same time."""
    env = cfg.env
    ask: list[tuple[str, Callable[[Config], Line]]] = []
    if env.get("DEEPSEEK_API_KEY"):
        ask.append(("DeepSeek", deepseek))
    if env.get("TWITCH_CLIENT_ID") and env.get("TWITCH_CLIENT_SECRET"):
        ask.append(("Twitch", twitch))
    if env.get("DISCORD_BOT_TOKEN") and env.get("DISCORD_APPROVAL_CHANNEL_ID"):
        ask.append(("Discord", discord))
    ask += [("YouTube", youtube_login), ("Instagram", instagram_login)]

    def one(item: tuple[str, Callable[[Config], Line]]) -> Line:
        """One check. A crash counts as a failed check, and its text is not shown."""
        name, check = item
        try:
            return check(cfg)
        except Exception as exc:            # the message could hold a url with a key in it
            return False, f"{name} could not be checked ({type(exc).__name__})", "check the internet connection and try again"

    with ThreadPoolExecutor(len(ask)) as pool:
        return list(pool.map(one, ask))


def work(db: Database, days: float = 7) -> list[Line]:
    """Things that are waiting for the owner, or went wrong lately."""
    since = time.time() - days * 86400
    posts = {r["status"]: r["n"] for r in db.query(
        "SELECT status, COUNT(*) AS n FROM posts WHERE status IN ('unconfirmed', 'needs_login') "
        "OR (status = 'failed' AND COALESCE(updated_at, created_at) > ?) GROUP BY status", (since,))}
    lost = db.query("SELECT COUNT(*) AS n FROM candidates WHERE step IN ('lost', 'failed', 'timed_out') AND created_at > ?", (since,))[0]["n"]
    return [
        (not posts.get("unconfirmed"), f"posts that may be online: {posts.get('unconfirmed', 0)}",
         "look at the account, then answer in the dashboard or with !posts in Discord"),
        (not posts.get("needs_login"), f"posts waiting for a login: {posts.get('needs_login', 0)}", "log in again, see above"),
        (not posts.get("failed"), f"failed posts, last {days:g} days: {posts.get('failed', 0)}", "!posts in Discord shows why"),
        (not lost, f"moments lost or broken, last {days:g} days: {lost}", "run: clipforge stats  and look in data/logs"),
    ]
