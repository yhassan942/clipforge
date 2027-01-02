"""Stage 6 tests: the posting queue, both uploaders against fake platforms,
auto-post mode and its safety lock, and Discord buttons after a restart.
Nothing here reaches a real account."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from functools import partial
from types import SimpleNamespace as NS

import httpx
import pytest

from clipforge import config as config_module
from clipforge.posting import instagram, queue as posting, youtube
from clipforge.db import Database
from clipforge.posting.bundle import PostError

MB = 1024 * 1024


@pytest.fixture()
def sup(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "ROOT", tmp_path)
    config_module.get_config.cache_clear()
    cfg = config_module.get_config()
    for key in ("DISCORD_BOT_TOKEN", "TWITCH_CLIENT_ID", "DEEPSEEK_API_KEY"):
        cfg.env.pop(key, None)
    monkeypatch.setattr(cfg.settings.publish, "youtube_privacy", "public")   # whatever the owner's own file says
    from clipforge.supervisor import Supervisor

    yield Supervisor(cfg)
    config_module.get_config.cache_clear()


class FakeYouTube:
    """Keeps upload sessions like the real one. `script` breaks chosen requests."""

    def __init__(self):
        self.sessions, self.videos, self.meta, self.script, self.calls = {}, [], [], [], 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        body = request.read()
        step = self.script.pop(0) if self.script else None
        if isinstance(step, httpx.Response):
            return step
        if request.method == "POST":
            url = f"https://up.test/{len(self.sessions)}"
            self.sessions[url] = {"got": 0, "video": None}
            self.meta.append(json.loads(body))
            return httpx.Response(200, headers={"Location": url})
        session = self.sessions.get(str(request.url))
        if not session:
            return httpx.Response(404)
        found = re.fullmatch(r"bytes (?:(\d+)-(\d+)|\*)/(\d+)", request.headers["content-range"])
        if found[1] is not None and not session["video"]:
            assert int(found[1]) == session["got"] and len(body) == int(found[2]) - int(found[1]) + 1
            session["got"] += len(body)
            if session["got"] == int(found[3]):
                session["video"] = f"vid{len(self.videos)}"
                self.videos.append(session["video"])
        if step == "drop":                  # it arrived, but the answer is lost
            raise httpx.ReadError("gone")
        if session["video"]:
            return httpx.Response(200, json={"id": session["video"], "status": {"privacyStatus": self.meta[-1]["status"]["privacyStatus"]}})
        return httpx.Response(308, headers={"Range": f"bytes=0-{session['got'] - 1}"} if session["got"] else {})


class FakeInstagram:
    def __init__(self):
        self.status, self.published, self.script, self.boxes, self.got = "FINISHED", 0, {}, 0, 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, body = request.url.path, request.read()
        assert "token" not in str(request.url)
        name = "upload" if "rupload" in request.url.host else path.rpartition("/")[2]
        step = self.script.pop(name, None)
        if isinstance(step, httpx.Response):
            return step
        if name == "media":
            self.boxes += 1
            return httpx.Response(200, json={"id": f"box{self.boxes}"})
        if name == "upload":
            assert request.headers["authorization"] == "OAuth secret" and request.headers["offset"] == "0"
            assert int(request.headers["file_size"]) == len(body)
            self.got = len(body)
            return httpx.Response(200, json={"success": True})
        if name == "media_publish":
            self.published += 1
            self.status = "PUBLISHED"
            if step == "drop":
                raise httpx.ReadTimeout("gone")
            return httpx.Response(200, json={"id": "m1"})
        if name.startswith("box"):
            return httpx.Response(200, json={"status_code": self.status})
        return httpx.Response(200, json={"permalink": "https://www.instagram.com/reel/abc/"})


@pytest.fixture()
def yt(monkeypatch):
    fake = FakeYouTube()
    youtube.TOKEN.write_text("{}")
    monkeypatch.setattr(youtube, "_access_token", lambda: "secret")
    monkeypatch.setattr(youtube, "upload", partial(youtube.upload, http=httpx.Client(transport=httpx.MockTransport(fake))))
    return fake


@pytest.fixture()
def ig(monkeypatch):
    fake = FakeInstagram()
    instagram.TOKEN.write_text(json.dumps({"id": "me", "token": "secret", "username": "clips"}))
    monkeypatch.setattr(instagram, "upload", partial(
        instagram.upload, http=httpx.Client(transport=httpx.MockTransport(fake)), sleep=lambda s: None))
    return fake


def add_clip(sup, score=90, size=1000, **fields):
    n = len(sup.db.query("SELECT id FROM clips"))
    f = sup.cfg.path("clips", f"c{n}", "clip.mp4")
    f.parent.mkdir(parents=True)
    f.write_bytes(b"v" * size)
    return sup.db.insert("clips", **{**dict(
        streamer="Kai", platform="twitch", handle="kai", category="IRL", start_s=0.0, end_s=9.0, layout="FULLCAM",
        file_path=str(f), preview_path=str(f), score=score, title=f"clip {n}", hashtags_json=["#a"],
        quality_flags_json=[], approval_status="pending", kind="short"), **fields})


def judged(sup, yes, no, score=90):
    for i in range(yes + no):
        add_clip(sup, score, approval_status="approved" if i < yes else "rejected", decided_at=time.time())


def due(sup):
    """Forget waiting times, as if they had passed."""
    sup.db.write(("UPDATE posts SET next_try = 0", ()))


def post(sup, platform="youtube"):
    return sup.db.query("SELECT * FROM posts WHERE platform = ? ORDER BY id DESC LIMIT 1", (platform,))[0]


def news(sup):
    text = "\n".join(t for _, t in sup.posting.news())
    for i, _ in sup.posting.news():
        sup.posting.told(i, sup.db.get("posts", i)["status"])
    return text


# The uploaders and the queue

def test_an_approved_clip_uploads_in_parts_and_the_owner_is_told(sup, yt):
    clip = add_clip(sup, size=17 * MB)
    assert sup.posting.approve(clip, "me") and not sup.posting.approve(clip, "me")
    assert sup.posting.run_one("youtube") and not sup.posting.run_one("youtube")
    assert yt.videos == ["vid0"] and yt.sessions["https://up.test/0"]["got"] == 17 * MB
    p = post(sup)
    assert p["status"] == "posted" and p["url"].endswith("/vid0") and p["privacy"] == "public"
    text = news(sup)
    assert "To change it: https://studio.youtube.com/video/vid0" in text and news(sup) == ""
    assert {r["status"] for r in sup.db.query("SELECT status FROM posts WHERE platform != 'youtube'")} == {"bundle_pending"}


def test_a_private_upload_says_only_the_owner_can_see_it(sup, yt):
    sup.cfg.settings.publish.youtube_privacy = "private"
    sup.posting.approve(add_clip(sup), "me")
    sup.posting.run_one("youtube")
    assert yt.meta[0]["status"]["privacyStatus"] == post(sup)["privacy"] == "private"
    assert "Only you can see it. To publish it: https://studio.youtube.com/video/vid0" in news(sup)


def test_an_account_without_a_channel_is_not_called_an_expired_login(sup, yt):
    yt.script = [httpx.Response(401, json={"error": {"code": 401, "message": "Unauthorized", "errors": [
        {"reason": "youtubeSignupRequired"}]}})]
    sup.posting.approve(add_clip(sup), "me")
    sup.posting.run_one("youtube")
    text = news(sup)
    assert post(sup)["status"] == "failed" and "no YouTube channel" in text and "youtube-connect" not in text


def test_double_tap_on_approve_makes_one_post(sup, yt):
    clip = add_clip(sup)

    async def run():
        taps = await asyncio.gather(*(sup.approve_clip(clip, "me") for _ in range(3)))
        for t in list(sup._background):
            t.cancel()
        return taps
    assert sorted(asyncio.run(run())) == [False, False, True]
    due(sup)
    while sup.posting.run_one("youtube"):
        due(sup)
    assert len(yt.videos) == 1 and len(sup.db.query("SELECT id FROM posts WHERE platform = 'youtube'")) == 1


def test_the_database_refuses_a_second_live_post(sup):
    import sqlite3
    clip = add_clip(sup)
    sup.db.insert("posts", clip_id=clip, platform="youtube", status="posted")
    with pytest.raises(sqlite3.IntegrityError):
        sup.db.insert("posts", clip_id=clip, platform="youtube", status="queued")


def test_restart_in_the_middle_of_an_upload_goes_on_where_it_stopped(sup, yt):
    sup.posting.approve(add_clip(sup, size=17 * MB), "me")
    yt.script = [None, None, "drop"]            # two parts arrive, then the PC loses the connection
    sup.posting.run_one("youtube")
    sup.db.write(("UPDATE posts SET status = 'uploading' WHERE platform = 'youtube'", ()))     # and dies there
    again = posting.Posting(sup.cfg, Database(sup.cfg.path("clipforge.db")))
    again.recover("youtube")
    assert again.run_one("youtube")
    assert len(yt.sessions) == 1 and yt.videos == ["vid0"] and post(sup)["status"] == "posted"


def test_restart_after_the_last_part_does_not_upload_twice(sup, yt):
    sup.posting.approve(add_clip(sup), "me")
    yt.script = [None, "drop"]                  # YouTube finished it; the answer never came
    sup.posting.run_one("youtube")
    assert yt.videos == ["vid0"] and post(sup)["status"] == "queued"
    due(sup)
    sup.posting.run_one("youtube")
    assert yt.videos == ["vid0"] and post(sup)["status"] == "posted"


def test_unknown_outcome_is_handed_to_the_owner_not_repeated(sup, yt):
    sup.posting.approve(add_clip(sup), "me")
    yt.script = [None, "drop"]
    sup.posting.run_one("youtube")
    yt.sessions.clear()
    due(sup)
    sup.posting.run_one("youtube")
    assert post(sup)["status"] == "unconfirmed" and len(yt.videos) == 1
    text = news(sup)
    assert "Not sure whether" in text and "!posts confirm" in text and "!posts repost" in text


def test_a_rejected_clip_that_may_be_online_is_checked_not_dropped(sup, yt):
    sup.db.set_switch("post_mode", "auto")
    clip = add_clip(sup)
    sup.posting.add_auto(clip, ["youtube"])
    yt.script = [None, "drop"]
    sup.posting.run_one("youtube")
    assert sup.posting.reject(clip, "other")
    due(sup)
    sup.posting.run_one("youtube")
    assert post(sup)["status"] == "posted" and "You rejected this clip" in news(sup)


def test_expired_login_holds_every_post_until_connected_again(sup, yt, monkeypatch):
    for _ in range(3):
        sup.posting.approve(add_clip(sup), "me")

    def expired():
        raise PostError("login", "the YouTube login has expired", youtube.LOGIN_STEP)
    monkeypatch.setattr(youtube, "_access_token", expired)
    sup.posting.run_one("youtube")
    rows = sup.db.query("SELECT status, tries FROM posts WHERE platform = 'youtube'")
    assert [(r["status"], r["tries"]) for r in rows] == [("needs_login", 0)] * 3
    text = news(sup)
    assert text.count("on hold") == 1 and "clipforge youtube-connect" in text
    assert not sup.posting.run_one("youtube")
    monkeypatch.setattr(youtube, "_access_token", lambda: "new")
    os.utime(youtube.TOKEN, (time.time() + 5,) * 2)
    assert sup.posting.run_one("youtube") and len(yt.videos) == 1


def test_an_expired_google_login_is_recognised(monkeypatch):
    from google.auth.exceptions import RefreshError, TransportError
    from google.oauth2.credentials import Credentials
    old = {"token": "x", "refresh_token": "r", "client_id": "c", "client_secret": "s", "expiry": "2020-01-01T00:00:00Z"}
    youtube.TOKEN.write_text(json.dumps(old))

    def broken(exc):
        def refresh(self, request):
            raise exc
        return refresh
    for exc, kind in ((RefreshError("invalid_grant"), "login"), (TransportError("offline"), "retry")):
        monkeypatch.setattr(Credentials, "refresh", broken(exc))
        with pytest.raises(PostError) as caught:
            youtube._access_token()
        assert caught.value.kind == kind
    youtube.TOKEN.write_text("not json")
    with pytest.raises(PostError) as caught:
        youtube._access_token()
    assert caught.value.kind == "login"


def test_a_failing_upload_is_retried_then_handed_back(sup, yt):
    clip = add_clip(sup)
    sup.posting.approve(clip, "me")
    for n in range(1, 5):
        yt.script = [httpx.Response(503)]
        due(sup)
        sup.posting.run_one("youtube")
        text = news(sup)
        assert "Next step:" in text and post(sup)["tries"] == n
        assert post(sup)["status"] == ("failed" if n == 4 else "queued")
        if n < 4:
            assert not sup.posting.run_one("youtube")       # waits before the next try
    number = post(sup)["id"]
    assert f"!posts retry {number}" in text
    assert "back in the queue" in asyncio.run(sup.handle_command("posts", f"retry {number}"))
    sup.posting.run_one("youtube")
    assert post(sup)["status"] == "posted" and not sup.posting.retry(number)


def test_youtube_limits_and_refusals(sup, yt):
    def refuse(code, reason):
        return httpx.Response(code, json={"error": {"message": "no", "errors": [{"reason": reason}]}})
    sup.posting.approve(add_clip(sup), "me")
    yt.script = [refuse(403, "quotaExceeded")]
    sup.posting.run_one("youtube")
    assert post(sup)["next_try"] > time.time() + 5 * 3600
    yt.script = [refuse(400, "invalidTitle")]
    due(sup)
    sup.posting.run_one("youtube")
    assert post(sup)["status"] == "failed" and "by hand" in news(sup)


def test_missing_file_is_reported(sup, yt):
    clip = add_clip(sup)
    sup.posting.approve(clip, "me")
    os.remove(sup.db.get("clips", clip)["file_path"])
    sup.posting.run_one("youtube")
    assert "video file is gone" in news(sup) and yt.calls == 0


def test_there_is_no_limit_of_our_own(sup, yt):
    for _ in range(12):
        sup.posting.approve(add_clip(sup), "me")
    while sup.posting.run_one("youtube"):
        pass
    assert len(yt.videos) == 12


def test_a_platform_limit_holds_every_post_and_loses_none(sup, yt):
    for _ in range(3):
        sup.posting.approve(add_clip(sup), "me")
    for _ in range(6):                          # longer than the number of tries a broken upload gets
        due(sup)
        yt.script = [httpx.Response(403, json={"error": {"message": "no", "errors": [{"reason": "quotaExceeded"}]}})]
        assert sup.posting.run_one("youtube") and not sup.posting.run_one("youtube")
        assert news(sup).count("limit is used up") == 1
    due(sup)
    while sup.posting.run_one("youtube"):
        pass
    assert len(yt.videos) == 3


def test_pause_stops_even_a_running_upload_and_survives_a_restart(sup, yt):
    clip = add_clip(sup, size=17 * MB)
    sup.posting.approve(clip, "me")
    real, seen = sup.posting._check, []

    def check(*a):
        seen.append(1)
        if len(seen) == 4:                      # after the first part
            asyncio.run(sup.handle_command("pause", "posting"))
        real(*a)
    sup.posting._check = check
    sup.posting.run_one("youtube")
    assert post(sup)["status"] == "queued" and post(sup)["tries"] == 0 and not yt.videos
    again = posting.Posting(sup.cfg, Database(sup.cfg.path("clipforge.db")))
    assert again.paused and not again.run_one("youtube")
    asyncio.run(sup.handle_command("resume", "posting"))
    assert again.run_one("youtube") and len(yt.sessions) == 1 and yt.videos == ["vid0"]


def test_instagram_posts_once_even_when_the_answer_is_lost(sup, ig):
    clip = add_clip(sup)
    sup.posting.approve(clip, "me")
    ig.script = {"media_publish": "drop"}
    sup.posting.run_one("instagram")
    assert post(sup, "instagram")["status"] == "queued" and ig.published == 1
    due(sup)
    sup.posting.run_one("instagram")
    assert post(sup, "instagram")["status"] == "posted" and ig.published == 1 and ig.boxes == 1 and ig.got == 1000


def test_instagram_waits_for_processing_and_reads_its_errors(sup, ig):
    sup.posting.approve(add_clip(sup), "me")
    ig.status = "IN_PROGRESS"
    sup.posting.run_one("instagram")
    assert ig.published == 0 and "still processing" in news(sup)
    ig.status = "FINISHED"
    due(sup)
    sup.posting.run_one("instagram")
    assert ig.boxes == 1 and post(sup, "instagram")["url"].endswith("/reel/abc/")
    due(sup)
    sup.posting.approve(add_clip(sup), "me")
    for code, status, word in ((9, "queued", "limit"), (190, "needs_login", "instagram-connect")):
        ig.script = {"media": httpx.Response(400, json={"error": {"code": code, "message": "x"}})}
        due(sup)
        sup.posting.run_one("instagram")
        assert post(sup, "instagram")["status"] == status and word in news(sup)


def test_instagram_connect_keeps_the_page_login_only():
    def meta(request):
        if request.url.path.endswith("access_token"):
            assert b"short" in request.read()
            return httpx.Response(200, json={"access_token": "long"})
        assert request.headers["authorization"] == "Bearer long"
        return httpx.Response(200, json={"data": [{"name": "no ig", "access_token": "a"}, {
            "name": "P", "access_token": "page", "instagram_business_account": {"id": "9", "username": "clips"}}]})
    http = httpx.Client(transport=httpx.MockTransport(meta))
    assert instagram.connect("1", "topsecret", "short", http) == "clips"
    assert json.loads(instagram.TOKEN.read_text()) == {"id": "9", "username": "clips", "token": "page"}


# Posting without the owner

def show(sup, clip):
    asyncio.run(sup._show(sup.db.get("clips", clip)))
    return sup.db.query("SELECT * FROM posts WHERE clip_id = ?", (clip,))


def test_ask_me_is_the_default_and_posts_nothing(sup, yt, ig):
    assert not show(sup, add_clip(sup, 99)) and "Ask me" in sup.posting.summary()


def test_auto_post_takes_only_clean_clips_above_the_score(sup, yt, ig):
    asyncio.run(sup.handle_command("autopost", "on"))
    for fields in (dict(score=84), dict(quality_flags_json=["letterbox"]), dict(no_auto="judged without your taste"),
                   dict(kind="longcut")):
        assert not show(sup, add_clip(sup, **fields)), fields
    clip = add_clip(sup)
    assert [(p["platform"], p["status"], p["auto"]) for p in show(sup, clip)] == [("youtube", "queued", 1)]
    sup.posting.run_one("youtube")
    assert yt.meta[0]["status"]["privacyStatus"] == "private" and "Auto-posted" in news(sup)
    # The answer still counts, and approving it afterwards does not post it again.
    assert sup.posting.approve(clip, "me")
    due(sup)
    assert not sup.posting.run_one("youtube") and len(yt.videos) == 1
    assert post(sup, "instagram")["status"] == "queued"


def test_public_only_after_27_of_30_and_private_again_below_8_in_10(sup, yt, ig):
    sup.posting.set_auto(True)
    judged(sup, 26, 0)
    assert not sup.posting.record()["public"]           # 26 of 26 is not 30 clips
    judged(sup, 0, 4)
    judged(sup, 0, 3, score=60)                         # low clips say nothing about high ones
    assert not sup.posting.record()["public"]
    judged(sup, 27, 0)
    assert (sup.posting.record()["approved"], sup.posting.record()["of"]) == (27, 30)
    assert sup.posting.record()["public"]
    assert {p["platform"] for p in show(sup, add_clip(sup))} == {"youtube", "instagram"}
    judged(sup, 0, 3)
    assert sup.posting.record()["public"]               # between 24 and 27: stays as it is
    judged(sup, 0, 4)
    assert not sup.posting.record()["public"]
    # What was queued while it was public follows the lock.
    sup.posting.run_one("youtube"), sup.posting.run_one("instagram")
    assert yt.meta[0]["status"]["privacyStatus"] == "private"
    assert ig.boxes == 0 and post(sup, "instagram")["status"] == "cancelled"


def test_lowering_the_score_starts_the_count_over(sup):
    judged(sup, 30, 0)
    assert sup.posting.record()["public"]
    judged(sup, 4, 6, score=70)
    sup.cfg.settings.publish.auto_min_score = 60
    assert not sup.posting.record()["public"]


def test_reject_or_ask_me_stops_a_waiting_auto_post(sup, yt):
    sup.posting.set_auto(True)
    one, two = add_clip(sup), add_clip(sup)
    show(sup, one), show(sup, two)
    sup.posting.reject(one, "other")
    sup.posting.set_auto(False)
    assert {p["status"] for p in sup.db.query("SELECT status FROM posts")} == {"cancelled"}
    assert not sup.posting.run_one("youtube")
    assert sup.posting.approve(two, "me") and sup.posting.run_one("youtube") and len(yt.videos) == 1


def test_a_waiting_auto_post_the_owner_approves_goes_out_with_their_privacy(sup, yt):
    sup.posting.set_auto(True)
    clip = add_clip(sup)
    show(sup, clip)
    sup.posting.approve(clip, "me")
    sup.posting.run_one("youtube")
    assert yt.meta[0]["status"]["privacyStatus"] == "public"


# Around it

def test_cleanup_keeps_clips_that_still_have_to_be_posted(sup, yt):
    from clipforge.supervisor import cleanup_disk
    waiting, other = add_clip(sup), add_clip(sup)
    sup.posting.approve(waiting, "me")
    for c in (waiting, other):
        os.utime(sup.cfg.path("clips", f"c{c - 1}"), (time.time() - 30 * 86400,) * 2)
    cleanup_disk(sup.cfg, set(), sup.posting.keep_files())
    assert os.path.exists(sup.db.get("clips", waiting)["file_path"])
    assert not os.path.exists(sup.db.get("clips", other)["file_path"])


def test_approvals_expire_after_12_hours_but_auto_posts_stay_open(sup):
    old = time.time() - 13 * 3600
    clips = [add_clip(sup, discord_message_id="1", created_at=old),
             add_clip(sup, discord_message_id="2", created_at=time.time() - 11 * 3600),
             add_clip(sup, discord_message_id="3", created_at=old, auto_post=1)]
    assert sup.expire_old() == clips[:1]
    assert not sup.posting.approve(clips[0], "me") and sup.posting.approve(clips[2], "me")


def test_discord_buttons_work_after_a_restart(sup, yt):
    from clipforge.review.discord_bot import ApprovalBot
    clip = add_clip(sup, discord_message_id="555")
    auto = add_clip(sup, discord_message_id="556", auto_post=1)
    add_clip(sup, discord_message_id="557", approval_status="approved")
    sup.cfg.env.update(DISCORD_BOT_TOKEN="x", DISCORD_APPROVAL_CHANNEL_ID="1", DISCORD_OWNER_USER_ID="7")
    said = []

    async def run():
        bot = sup.bot = ApprovalBot(sup.cfg, sup.db, sup)
        bot.restore_views()
        assert set(bot.views) == {clip, auto}
        assert {v.message.id for v in bot.views.values()} == {555, 556}
        assert [i.label for i in bot.views[auto].children] == ["Approve", "Reject"]
        view = bot.views[clip]
        assert view.is_persistent() and len({i.custom_id for i in view.children}) == 8

        async def nothing(*a, **k):
            return None

        async def say(text, **k):
            said.append(text)
        view.message = NS(edit=nothing)
        bot.send_bundle = nothing
        tap = NS(user=NS(id=7), response=NS(defer=nothing), followup=NS(send=say))
        button = next(i for i in view.children if i.label == "Approve")
        await asyncio.gather(button.callback(tap), button.callback(tap))
        for t in list(sup._background):
            t.cancel()
    asyncio.run(run())
    assert said == ["That clip was already handled."]
    assert sup.db.get("clips", clip)["approved_by"] == "7" and post(sup)["status"] == "queued"


def test_news_waits_for_discord(sup, yt, monkeypatch):
    sup.posting.approve(add_clip(sup), "me")
    sup.posting.run_one("youtube")
    heard = []

    async def run():
        async def notify(text):
            heard.append(text)
            return len(heard) > 1
        sup.bot.notify = notify
        monkeypatch.setattr("clipforge.supervisor.POSTING_POLL_S", 0.01)
        task = asyncio.create_task(sup._news_loop())
        await asyncio.sleep(0.3)
        task.cancel()
    asyncio.run(run())
    assert len(heard) == 2 and heard[0] == heard[1]


def test_dashboard_switches_and_refuses_other_websites(sup, yt):
    from fastapi.testclient import TestClient
    from clipforge.review.dashboard import create_app
    clip = add_clip(sup)
    with TestClient(create_app(sup)) as web:
        evil = {"Origin": "https://evil.test"}
        assert web.post("/api/posting/auto?on=true", headers=evil).status_code == 403
        assert web.post(f"/api/clips/{clip}/approve", headers=evil).status_code == 403
        assert not sup.posting.auto
        assert web.post("/api/posting/auto?on=true", headers={"Origin": "http://testserver"}).status_code == 200
        assert web.post("/api/posting/pause?on=true").status_code == 200
        sup.posting.approve(clip, "me")
        state = web.get("/api/status").json()["posting"]
        assert state["auto"] and state["paused"] and state["rows"][0]["note"] == "waiting, posting is paused"
        assert web.post("/api/posts/999/retry").status_code == 409
    assert "PAUSED" in asyncio.run(sup.handle_command("posts", ""))


def test_an_old_database_is_upgraded(tmp_path):
    import sqlite3
    old = sqlite3.connect(tmp_path / "old.db")
    old.execute("CREATE TABLE posts (id INTEGER PRIMARY KEY, clip_id INTEGER, platform TEXT, status TEXT, url TEXT, "
                "error TEXT, created_at REAL, posted_at REAL)")
    old.execute("INSERT INTO posts (clip_id, platform, status) VALUES (1, 'youtube', 'manual_pending')")
    old.commit(), old.close()
    db = Database(tmp_path / "old.db")
    row = db.get("posts", 1)
    assert row["status"] == "manual_pending" and row["told"] == 1 and row["auto"] == 0


# The owner's own words about a rejection

def test_a_written_reason_reaches_the_editor_and_the_rule_writer(sup):
    from clipforge.pipeline.process import taste_examples
    from clipforge.pipeline.taste import describe, facts_of
    clip = add_clip(sup, what_happens="He opens a menu.")

    async def run():
        assert not sup.add_note(clip, "too early")          # not rejected yet
        assert await sup.reject_clip(clip, "no payoff")
        assert sup.add_note(clip, "you never see\nwhat he laughs at") and not sup.add_note(clip, "  ")
        await asyncio.gather(*sup._background)
    asyncio.run(run())
    row = sup.db.get("clips", clip)
    said = 'no payoff; in their words: "you never see what he laughs at"'
    assert taste_examples(sup.db) == [f"REJECTED ({said}): He opens a menu."]
    assert said in describe(row, facts_of(row)) and "laughs" not in describe(row, facts_of(row), blind=True)


def test_a_written_reason_is_learned_from_at_once(sup, monkeypatch):
    from clipforge.pipeline import taste
    for i in range(4):
        add_clip(sup, what_happens="x", approval_status="approved" if i < 2 else "rejected")
    sup.cfg.env["DEEPSEEK_API_KEY"] = "test"
    studied = []

    async def study(cfg, db, clips, facts):
        studied.append([c["reject_note"] for c in clips if c.get("reject_note")])
        return {"wants": [{"rule": "r", "support": 2, "against": 0}], "avoids": []}
    monkeypatch.setattr(taste, "study", study)

    async def run():
        assert await taste.learn(sup.cfg, sup.db) and not await taste.learn(sup.cfg, sup.db)
        assert sup.add_note(4, "I have seen this joke before")
        await asyncio.gather(*sup._background)
        assert not await taste.learn(sup.cfg, sup.db)       # and only once
    asyncio.run(run())
    assert studied == [[], ["I have seen this joke before"]]


def test_rejecting_in_discord_offers_a_text_box(sup):
    from clipforge.review.discord_bot import ApprovalBot, ClipView, NoteModal, NoteView, RejectView
    clip = add_clip(sup)
    shown = []

    async def run():
        bot = sup.bot = ApprovalBot(sup.cfg, sup.db, sup)

        async def edit(content, view):
            shown.append((content, view))

        async def send_modal(modal):
            shown.append(("modal", modal))
        tap = NS(response=NS(edit_message=edit, send_modal=send_modal))
        menu = RejectView(ClipView(bot, clip))
        menu.select._values = ["no payoff"]
        await menu.chosen(tap)
        assert sup.db.get("clips", clip)["approval_status"] == "rejected"       # saved even if nothing is written
        assert isinstance(shown[-1][1], NoteView)
        await shown[-1][1].children[0].callback(tap)
        modal = shown[-1][1]
        assert isinstance(modal, NoteModal)
        modal.note._value = "the end is cut off"
        await modal.on_submit(tap)
        await asyncio.gather(*sup._background)
    asyncio.run(run())
    assert shown[-1][0].startswith("Saved") and sup.db.get("clips", clip)["reject_note"] == "the end is cut off"


def test_the_words_can_be_edited_in_discord(sup):
    from clipforge.review.discord_bot import ApprovalBot, ClipView, TitleModal, clip_embed
    clip = add_clip(sup, caption="old", hook_text="Hook", clip_type="funny",
                    tiktok_caption="old tt", quality_flags_json=["static", "words: hook needs 3 to 7 words"])
    shown = []

    async def run():
        sup.bot = ApprovalBot(sup.cfg, sup.db, sup)

        async def edit(embed):
            shown.append(embed)
        form = TitleModal(ClipView(sup.bot, clip))
        assert form.new_caption.default == "old" and form.new_tags.default == "#a" and form.to_dict()
        assert form.new_tiktok.default == "old tt"
        before = {f.name: f.value for f in clip_embed(sup.db.get("clips", clip)).fields}
        assert before["TikTok caption"] == "old tt" and before["⚠️ Check the words"] == "hook needs 3 to 7 words"
        assert before["Quality notes"] == "static"
        form.new_tiktok._value = "new tt"
        form.new_title._value, form.new_hook._value = "New title", "Hook"
        form.new_caption._value, form.new_tags._value = "new words", "#GTA6 cops #cops"
        await form.on_submit(NS(response=NS(edit_message=edit)))
    asyncio.run(run())
    row = sup.db.get("clips", clip)
    assert (row["title"], row["caption"], row["hashtags"]) == ("New title", "new words", ["#gta6", "#cops"])
    assert row["tiktok_caption"] == "new tt" and row["quality_flags"] == ["static"]      # the owner has read the words
    assert "new words" in [f.value for f in shown[0].fields]


# ---- clips approved before the account was connected ------------------------------------


def test_clips_approved_before_connecting_can_be_uploaded_later(sup, tmp_path, yt):
    token = youtube.TOKEN.read_text()
    youtube.TOKEN.unlink()                                  # not connected yet
    clip = add_clip(sup)
    assert sup.posting.approve(clip, "me")
    sup.db.write(("UPDATE posts SET status = 'manual_pending' WHERE status = 'bundle_pending'", ()))
    assert sup.posting.missed() == []                       # nowhere to send it

    youtube.TOKEN.write_text(token)
    assert not sup.posting.run_one("youtube")               # connecting alone sends nothing
    missed = sup.posting.missed()
    assert [(m["clip_id"], m["platform"]) for m in missed] == [(clip, "youtube")]
    assert sup.posting.send_missed(missed[0]["id"]) and not sup.posting.send_missed(missed[0]["id"])
    assert sup.posting.run_one("youtube") and not sup.posting.run_one("youtube")
    assert len(yt.videos) == 1 and sup.posting.missed() == []


def test_upload_command_lists_first_and_uploads_only_what_is_asked(sup, tmp_path, yt, monkeypatch):
    from typer.testing import CliRunner

    from clipforge import cli
    monkeypatch.setattr(cli, "get_config", lambda: sup.cfg)
    monkeypatch.setattr(cli, "setup_logging", lambda *a: None)
    sup.cfg.settings.publish.youtube_privacy = "private"
    clips = [add_clip(sup) for _ in range(2)]
    for c in clips:
        sup.posting.approve(c, "me")
    sup.db.write(("UPDATE posts SET status = 'manual_pending'", ()))

    listed = CliRunner().invoke(cli.app, ["upload"])
    assert listed.exit_code == 0 and "--all" in listed.output and yt.videos == []
    sent = CliRunner().invoke(cli.app, ["upload", str(clips[1])])
    assert sent.exit_code == 0 and "uploaded as private" in sent.output
    assert len(yt.videos) == 1 and yt.meta[0]["status"]["privacyStatus"] == "private"
    assert [m["clip_id"] for m in sup.posting.missed()] == [clips[0]]
    again = CliRunner().invoke(cli.app, ["upload", str(clips[1])])
    assert again.exit_code == 1 and "not in the list" in again.output and len(yt.videos) == 1


def test_upload_command_says_why_it_did_not_work(sup, tmp_path, yt, monkeypatch):
    from typer.testing import CliRunner

    from clipforge import cli
    monkeypatch.setattr(cli, "get_config", lambda: sup.cfg)
    monkeypatch.setattr(cli, "setup_logging", lambda *a: None)
    clip = add_clip(sup)
    sup.posting.approve(clip, "me")
    sup.db.write(("UPDATE posts SET status = 'manual_pending'", ()))
    yt.script = [httpx.Response(401, json={"error": {"errors": [{"reason": "authError"}], "message": "Invalid Credentials"}})]
    result = CliRunner().invoke(cli.app, ["upload", "--all"])
    assert result.exit_code == 1 and "needs_login" in result.output and "youtube-connect" in result.output
