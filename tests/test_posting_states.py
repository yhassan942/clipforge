"""The posting states added after Stage 6: "processing", "unconfirmed" and the
limits on posts made without the owner. Fake platforms only."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time

import httpx
import pytest
from test_posting import add_clip, due, ig, news, post, sup, yt  # noqa: F401 (fixtures)

from clipforge.posting import youtube
from clipforge.db import Database


def lost(sup, yt) -> int:
    """A post whose last part arrived, and whose answer and session were lost."""
    clip = add_clip(sup)
    sup.posting.approve(clip, "me")
    yt.script = [None, "drop"]
    sup.posting.run_one("youtube")
    yt.sessions.clear()
    due(sup)
    sup.posting.run_one("youtube")
    assert post(sup)["status"] == "unconfirmed"
    return post(sup)["id"]


def test_an_unconfirmed_post_is_never_sent_again_by_itself(sup, yt):
    n = lost(sup, yt)
    calls = yt.calls
    for _ in range(3):
        due(sup)
        sup.posting.recover("youtube")
        assert not sup.posting.run_one("youtube")
    assert yt.calls == calls and len(yt.videos) == 1
    assert not sup.posting.retry(n)                     # the button for failed posts does not send it either
    with pytest.raises(sqlite3.IntegrityError):         # and the database refuses a second one
        sup.db.insert("posts", clip_id=post(sup)["clip_id"], platform="youtube", status="queued")


def test_the_owner_settles_an_unconfirmed_post(sup, yt):
    n = lost(sup, yt)
    assert "marked as online" in asyncio.run(sup.handle_command("posts", f"confirm {n}"))
    assert post(sup)["status"] == "posted" and not sup.posting.settle(n, False)
    sup.db.update("posts", n, status="unconfirmed")
    assert "back in the queue" in asyncio.run(sup.handle_command("posts", f"repost {n}"))
    sup.posting.run_one("youtube")
    assert post(sup)["status"] == "posted" and len(yt.videos) == 2
    assert "Usage" in asyncio.run(sup.handle_command("posts", f"repost {n}"))


def test_giving_up_after_the_last_part_is_unconfirmed_not_failed(sup, yt):
    sup.posting.approve(add_clip(sup), "me")
    yt.script = [None, "drop"]
    sup.posting.run_one("youtube")
    for _ in range(sup.cfg.settings.publish.max_tries):
        yt.script = [httpx.Response(503)]
        due(sup)
        sup.posting.run_one("youtube")
    assert post(sup)["status"] == "unconfirmed"


class Reads:
    """YouTube's read-only answers."""

    def __init__(self, monkeypatch, *statuses, uploads=()):
        self.statuses, self.uploads, self.asked = list(statuses), list(uploads), 0
        youtube.TOKEN.write_text(json.dumps({"scopes": youtube.SCOPES}))
        client = httpx.Client(transport=httpx.MockTransport(self))
        monkeypatch.setattr(youtube, "_read", lambda what, params, http, real=youtube._read: real(what, params, client))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        self.asked += 1
        name = request.url.path.rpartition("/")[2]
        if name == "channels":
            return httpx.Response(200, json={"items": [{"contentDetails": {"relatedPlaylists": {"uploads": "UU1"}}}]})
        if name == "playlistItems":
            return httpx.Response(200, json={"items": [{"snippet": {
                "title": t, "publishedAt": at, "resourceId": {"videoId": v}}} for t, at, v in self.uploads]})
        step = self.statuses.pop(0)
        return step if isinstance(step, httpx.Response) else httpx.Response(200, json={"items": [step] if step else []})


WORKING = {"status": {"uploadStatus": "uploaded"}, "processingDetails": {"processingStatus": "processing"}}
DONE = {"status": {"uploadStatus": "processed"}, "processingDetails": {"processingStatus": "succeeded"}}


def test_an_upload_is_checked_until_youtube_has_processed_it(sup, yt, monkeypatch):
    reads = Reads(monkeypatch, WORKING, httpx.Response(503), DONE)
    sup.posting.approve(add_clip(sup), "me")
    sup.posting.run_one("youtube")
    assert post(sup)["status"] == "processing" and post(sup)["url"] and news(sup) == ""
    for want in ("processing", "processing", "posted"):     # still working, a failed question, done
        due(sup)
        sup.posting.check_one("youtube")
        assert post(sup)["status"] == want
    assert reads.asked == 3 and len(yt.videos) == 1 and "/vid0" in news(sup)


def test_a_video_youtube_refuses_is_reported(sup, yt, monkeypatch):
    Reads(monkeypatch, {"status": {"uploadStatus": "rejected", "rejectionReason": "duplicate"}})
    sup.posting.approve(add_clip(sup), "me")
    sup.posting.run_one("youtube")
    sup.posting.check_one("youtube")
    assert post(sup)["status"] == "failed" and "duplicate of another video" in news(sup)


def test_a_check_survives_a_restart_and_gives_up_in_the_end(sup, yt, monkeypatch):
    Reads(monkeypatch, WORKING)
    sup.posting.approve(add_clip(sup), "me")
    sup.posting.run_one("youtube")
    sup.posting.recover("youtube")
    assert post(sup)["status"] == "processing"
    sup.db.update("posts", post(sup)["id"], state_json={"video": "vid0", "since": time.time() - 3 * 3600})
    sup.posting.check_one("youtube")
    assert post(sup)["status"] == "posted" and len(yt.videos) == 1


def test_a_login_without_the_read_permission_still_posts(sup, yt):
    youtube.TOKEN.write_text(json.dumps({"scopes": youtube.SCOPES[:1]}))
    assert not youtube.can_check()
    sup.posting.approve(add_clip(sup), "me")
    sup.posting.run_one("youtube")
    assert post(sup)["status"] == "posted"


def test_an_unconfirmed_post_that_is_on_the_channel_is_found(sup, yt, monkeypatch):
    n = lost(sup, yt)
    old, new = "2020-01-01T00:00:00Z", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    reads = Reads(monkeypatch, uploads=[("clip 0", old, "older"), ("another clip", new, "other")])
    sup.posting.check_one("youtube")
    assert post(sup)["status"] == "unconfirmed"         # same title but older, or another title: not ours
    reads.uploads.append(("clip 0", new, "vid0"))
    due(sup)
    sup.posting.check_one("youtube")
    assert post(sup)["status"] == "posted" and post(sup)["url"].endswith("/vid0") and post(sup)["id"] == n


def test_instagram_is_not_told_to_publish_twice(sup, ig):
    sup.posting.approve(add_clip(sup), "me")
    ig.script = {"media_publish": "drop"}
    sup.posting.run_one("instagram")
    ig.status = "FINISHED"                              # it says "ready", but the first order may still be running
    due(sup)
    sup.posting.run_one("instagram")
    assert post(sup, "instagram")["status"] == "unconfirmed" and ig.published == 1


def test_instagram_saying_no_is_only_believed_after_a_look(sup, ig):
    no = httpx.Response(400, json={"error": {"code": 9007, "message": "blocked"}})
    sup.posting.approve(add_clip(sup), "me")
    ig.script = {"media_publish": no}
    sup.posting.run_one("instagram")                    # it still waits to be published: really refused
    assert post(sup, "instagram")["status"] == "failed"
    sup.posting.approve(add_clip(sup), "me")
    ig.script, ig.status = {"media_publish": no}, "FINISHED"
    real = ig.__class__.__call__

    def published_anyway(self, request):
        reply = real(self, request)
        if request.url.path.endswith("media_publish"):
            self.status = "PUBLISHED"
        return reply
    ig.__class__.__call__ = published_anyway
    try:
        sup.posting.run_one("instagram")
    finally:
        ig.__class__.__call__ = real
    assert post(sup, "instagram")["status"] == "posted"


def autos(sup, count):
    sup.db.set_switch("post_mode", "auto")
    for _ in range(count):
        sup.posting.add_auto(add_clip(sup), ["youtube"])


def test_auto_posts_keep_their_distance_and_daily_limit(sup, yt):
    p = sup.cfg.settings.publish
    p.auto_gap_minutes, p.auto_per_day = 60, {"youtube": 2}
    autos(sup, 3)
    assert sup.posting.run_one("youtube") and not sup.posting.run_one("youtube")
    assert 3500 < sup.posting.auto_wait("youtube") <= 3600
    sup.db.write(("UPDATE posts SET posted_at = posted_at - 3700 WHERE status = 'posted'", ()))
    assert sup.posting.run_one("youtube")
    sup.db.write(("UPDATE posts SET posted_at = posted_at - 3700 WHERE status = 'posted'", ()))
    assert not sup.posting.run_one("youtube")           # the gap is over, the day's two are used up
    assert sup.posting.auto_wait("youtube") > 70000
    sup.posting.approve(add_clip(sup), "me")
    assert sup.posting.run_one("youtube")               # what the owner approves is never held back
    assert "at most 2 a day on YouTube" in sup.posting.summary()


def test_zero_means_no_limit_on_auto_posts(sup, yt):
    p = sup.cfg.settings.publish
    p.auto_gap_minutes, p.auto_per_day = 0, {"youtube": 0}
    autos(sup, 3)
    assert all(sup.posting.run_one("youtube") for _ in range(3))


def test_a_started_auto_upload_goes_on_despite_the_limits(sup, yt):
    p = sup.cfg.settings.publish
    p.auto_gap_minutes, p.auto_per_day = 60, {"youtube": 1}
    autos(sup, 2)
    yt.script = [None, "drop"]
    sup.posting.run_one("youtube")
    sup.db.write(("UPDATE posts SET auto = 1, status = 'posted', posted_at = ? WHERE id = 2", (time.time(),)))
    due(sup)
    assert sup.posting.run_one("youtube") and sup.db.get("posts", 1)["status"] == "posted"


def test_an_old_database_gets_the_wider_rule(tmp_path):
    db = Database(tmp_path / "a.db")
    db.conn.execute("DROP INDEX one_live_post")
    db.conn.execute("CREATE UNIQUE INDEX one_post ON posts (clip_id, platform) WHERE status IN ('queued', 'posted')")
    db.conn.commit()
    db.conn.close()
    names = {r["name"] for r in Database(tmp_path / "a.db").query("SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert "one_live_post" in names and "one_post" not in names


def test_the_dashboard_can_settle_a_post(sup, yt):
    from fastapi.testclient import TestClient

    from clipforge.review.dashboard import create_app

    n, web = lost(sup, yt), TestClient(create_app(sup))
    assert web.post(f"/api/posts/{n}/settle?online=true").status_code == 200 and post(sup)["status"] == "posted"
    assert web.post(f"/api/posts/{n}/settle?online=true").status_code == 409
