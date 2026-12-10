"""Uploads approved clips to YouTube with the official Data API.

EXPERIMENTAL: written from the API documentation; not yet tested against YouTube.

Important limit: YouTube locks videos uploaded by an API project that has not
passed its compliance audit to PRIVATE. Until your Google Cloud project is
audited, uploads land in YouTube Studio as private and you flip them to public
there (one tap in the YouTube Studio app). That still saves the phone upload.
"""
from __future__ import annotations

from pathlib import Path

from .config import ROOT, Config
from .util.log import get_logger

log = get_logger("youtube")
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
SECRETS = ROOT / "config" / "youtube_client_secret.json"
TOKEN = ROOT / "config" / "youtube.token.json"


def is_connected() -> bool:
    return TOKEN.exists()


def connect() -> None:
    """One-time browser login. Saves a refresh token next to the config."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not SECRETS.exists():
        raise FileNotFoundError(f"Put your OAuth client file at {SECRETS} (docs/INSTALL.md, YouTube upload).")
    flow = InstalledAppFlow.from_client_secrets_file(str(SECRETS), SCOPES)
    creds = flow.run_local_server(port=0)
    TOKEN.write_text(creds.to_json(), encoding="utf-8")


def _credentials():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        TOKEN.write_text(creds.to_json(), encoding="utf-8")
    return creds


def build_metadata(clip: dict, caption: str, privacy: str) -> dict:
    """Title (max 100 characters), description and tags for one upload."""
    tags = [t.lstrip("#") for t in (clip.get("hashtags") or [])]
    is_game = bool(clip.get("category")) and clip.get("category") not in ("Just Chatting", "IRL")
    return {
        "snippet": {"title": clip["title"][:100], "description": caption[:4900], "tags": tags,
                    "categoryId": "20" if is_game else "24"},
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }


def upload(clip: dict, caption: str, cfg: Config) -> str:
    """Upload one clip. Blocking; returns the video URL. Vertical videos of
    up to 3 minutes are treated as Shorts by YouTube automatically."""
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    youtube = build("youtube", "v3", credentials=_credentials(), cache_discovery=False)
    media = MediaFileUpload(str(Path(clip["file_path"])), mimetype="video/mp4", chunksize=8 * 1024 * 1024,
                            resumable=True)
    request = youtube.videos().insert(
        part="snippet,status", body=build_metadata(clip, caption, cfg.settings.publish.youtube_privacy),
        media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk(num_retries=3)
    url = f"https://www.youtube.com/shorts/{response['id']}"
    log.info("uploaded clip %s to %s", clip["id"], url)
    return url
