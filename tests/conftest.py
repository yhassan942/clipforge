import pytest


@pytest.fixture(autouse=True)
def no_real_accounts(tmp_path, monkeypatch):
    """Tests must never post with the owner's own logins."""
    from clipforge.posting import instagram, youtube

    monkeypatch.setattr(youtube, "TOKEN", tmp_path / "youtube.token.json")
    monkeypatch.setattr(instagram, "TOKEN", tmp_path / "instagram.token.json")
