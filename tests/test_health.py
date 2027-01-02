"""`clipforge doctor` asks each account, and says what is waiting for the owner."""
from __future__ import annotations

import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from test_posting import add_clip, sup  # noqa: F401 (fixture)

from clipforge import health
from clipforge.posting import instagram, youtube
from clipforge.review.dashboard import create_app
from clipforge.posting.bundle import PostError


@pytest.fixture
def logins(monkeypatch, tmp_path):
    monkeypatch.setattr(youtube, "TOKEN", tmp_path / "youtube.token.json")
    monkeypatch.setattr(instagram, "TOKEN", tmp_path / "instagram.token.json")
    monkeypatch.setattr(youtube, "_access_token", lambda: "t")
    return tmp_path


def youtube_token(age_days=1.0, scopes=youtube.SCOPES):
    youtube.TOKEN.write_text(json.dumps({"scopes": scopes, "connected_at": time.time() - age_days * 86400}))


def test_a_youtube_login_is_tried_not_only_looked_for(logins, monkeypatch):
    assert health.youtube_login(None)[:2] == (False, "YouTube not connected")
    youtube_token()
    assert health.youtube_login(None)[0]

    def expired():
        raise PostError("login", "the YouTube login has expired", "log in")

    monkeypatch.setattr(youtube, "_access_token", expired)
    ok, text, fix = health.youtube_login(None)
    assert not ok and "expired" in text and fix == "log in"


def test_a_youtube_login_that_ends_soon_or_cannot_read_is_reported(logins):
    youtube_token(age_days=6)
    ok, text, _ = health.youtube_login(None)
    assert not ok and "6 day(s) ago" in text
    youtube_token(scopes=youtube.SCOPES[:1])
    ok, text, _ = health.youtube_login(None)
    assert not ok and "only upload" in text


def test_the_login_date_survives_a_refresh(logins, monkeypatch):
    from google.oauth2 import credentials

    monkeypatch.undo()
    monkeypatch.setattr(youtube, "TOKEN", logins / "youtube.token.json")
    youtube.TOKEN.write_text(json.dumps({"client_id": "a", "client_secret": "b", "refresh_token": "c", "scopes": youtube.SCOPES,
                                         "connected_at": 123.0}))

    def refresh(self, request):
        self.token = "new"

    monkeypatch.setattr(credentials.Credentials, "refresh", refresh)
    assert youtube._access_token() == "new"
    saved = json.loads(youtube.TOKEN.read_text())
    assert saved["connected_at"] == 123.0 and saved["token"] == "new" and saved["refresh_token"] == "c"


def test_an_instagram_login_is_asked_for_its_name(logins):
    instagram.TOKEN.write_text(json.dumps({"id": "17", "token": "secret"}))
    web = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"username": "clips"})))
    assert instagram.whoami(web) == "clips"
    web = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, json={"error": {"code": 190, "message": "expired"}})))
    with pytest.raises(PostError):
        instagram.whoami(web)


def test_a_check_that_breaks_never_shows_the_key(sup, logins, monkeypatch):
    sup.cfg.env = {"DEEPSEEK_API_KEY": "sk-secret"}

    def broken(*a, **k):
        raise httpx.ConnectError("no route for sk-secret")

    monkeypatch.setattr(health.httpx, "get", broken)
    lines = health.accounts(sup.cfg)
    assert lines[0][:2] == (False, "DeepSeek could not be checked (ConnectError)")
    assert "sk-secret" not in str(lines)


def add_post(sup, status, age_days=0.0, platform="youtube", title="t"):
    clip = add_clip(sup, title=title)
    clip = clip if isinstance(clip, int) else clip["id"]
    at = time.time() - age_days * 86400
    return sup.db.insert("posts", clip_id=clip, platform=platform, status=status, created_at=at, updated_at=at)


def test_doctor_counts_what_waits_for_the_owner(sup):
    add_post(sup, "unconfirmed")
    add_post(sup, "failed")
    add_post(sup, "failed", age_days=30)
    ok = {text: fine for fine, text, _ in health.work(sup.db)}
    assert ok["posts that may be online: 1"] is False
    assert ok["failed posts, last 7 days: 1"] is False
    assert ok["posts waiting for a login: 0"] is True


def test_the_page_lists_what_needs_the_owner_first(sup):
    for status, age in (("posted", 0), ("failed", 20), ("failed", 1), ("queued", 0), ("unconfirmed", 2)):
        add_post(sup, status, age)
    assert [r["status"] for r in sup.posting.rows()] == ["unconfirmed", "failed", "queued", "posted", "failed"]


def test_the_page_gets_the_quality_numbers(sup):
    page = TestClient(create_app(sup))
    q = page.get("/api/quality").json()
    assert q["of"] == 0 and q["ranking"] is None and q["auto"]["score"] is None and q["enough"] == 10
    sup.db.insert("candidates", source="live", step="lost")
    assert page.get("/api/quality").json()["steps"] == [{"name": "lost when the app stopped", "n": 1}]
    assert 'id="quality"' in page.get("/").text
