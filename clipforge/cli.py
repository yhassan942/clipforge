"""The command line. Every `clipforge <word>` is one function here.

The functions only read the options and print the result; the work is done in the
folders next to this file. Imports inside a function keep the other commands fast.
"""
from __future__ import annotations

import asyncio
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import typer

from .config import ROOT, get_config
from .util import ffmpeg as ff
from .util.log import disable_console_quick_edit, setup_logging

app = typer.Typer(add_completion=False, help="ClipForge: live stream clipper.")
watchlist_app = typer.Typer(help="Priority list commands.")
app.add_typer(watchlist_app, name="watchlist")

ENV_KEYS = [
    ("DEEPSEEK_API_KEY", "DeepSeek API key (titles and scoring)"),
    ("TWITCH_CLIENT_ID", "Twitch app Client ID"),
    ("TWITCH_CLIENT_SECRET", "Twitch app Client Secret"),
    ("KICK_CLIENT_ID", "Kick app Client ID (Enter to skip)"),
    ("KICK_CLIENT_SECRET", "Kick app Client Secret (Enter to skip)"),
    ("DISCORD_BOT_TOKEN", "Discord bot token"),
    ("DISCORD_APPROVAL_CHANNEL_ID", "Discord approval channel ID"),
    ("DISCORD_OWNER_USER_ID", "Your Discord user ID"),
]


def _ok(flag: bool, required: bool = True) -> str:
    """The coloured word in front of a check."""
    if flag:
        return typer.style("OK  ", fg="green")
    return typer.style("FAIL", fg="red") if required else typer.style("skip", fg="yellow")


def run_checks() -> bool:
    """Print a line per requirement. Returns True when the must-haves pass."""
    from . import health
    from .db import Database
    from .posting.queue import Posting

    cfg = get_config()
    env = cfg.env
    must: list[bool] = []

    def line(ok: bool, text: str, fix: str = "", required: bool = True) -> None:
        """Print one check. Only required ones count for the result."""
        if required:
            must.append(ok)
        typer.echo(f"[{_ok(ok, required)}] {text}" + (f"\n        fix: {fix}" if fix and not ok else ""))

    line(sys.version_info >= (3, 11), f"Python {platform.python_version()}", "install Python 3.11 or newer")
    line(ff.have("ffmpeg") and ff.have("ffprobe"), "ffmpeg and ffprobe on PATH",
         "run: winget install Gyan.FFmpeg   then open a new terminal")
    if ff.have("ffmpeg"):
        line(ff.nvenc_works(), "GPU encoding (h264_nvenc)",
             "update the NVIDIA driver; clips still render on the CPU, slower", required=False)
        line(ff.cuda_decode_works(), "GPU decoding (-hwaccel cuda)",
             "update the NVIDIA driver; renders decode on the CPU instead, slower", required=False)
    line(ff.have("streamlink"), "streamlink", "pip install streamlink")
    line(ff.have("yt-dlp"), "yt-dlp (YouTube live status)", "pip install yt-dlp", required=False)
    try:
        import faster_whisper  # noqa: F401
        whisper = True
    except ImportError:
        whisper = False
    try:
        import cv2
        faces = hasattr(cv2, "CascadeClassifier")
    except ImportError:
        faces = False
    line(faces, "face detection (OpenCV 4)", 'pip install "opencv-python-headless<5"', required=False)
    line(whisper, "faster-whisper (captions)", 'pip install -e ".[transcribe]"', required=False)
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        typer.echo(f"       GPU: {out}")
    typer.echo(f"       hardware profile: {cfg.settings.hardware_profile} "
               f"(channels: {cfg.settings.workers.max_concurrent_channels}, "
               f"whisper: {cfg.settings.transcribe.model_gpu})")
    line(bool(env.get("DEEPSEEK_API_KEY")), "DEEPSEEK_API_KEY set",
         "run: clipforge setup  (without it, titles come from a template)", required=False)
    line(bool(env.get("TWITCH_CLIENT_ID") and env.get("TWITCH_CLIENT_SECRET")), "Twitch app keys set",
         "see docs/INSTALL.md (Twitch); Twitch streamers and discovery are skipped without it",
         required=False)
    line(bool(env.get("KICK_CLIENT_ID") and env.get("KICK_CLIENT_SECRET")), "Kick app keys set",
         "see docs/INSTALL.md (Kick); Kick streamers are skipped without it", required=False)
    line(bool(env.get("DISCORD_BOT_TOKEN") and env.get("DISCORD_APPROVAL_CHANNEL_ID")
              and env.get("DISCORD_OWNER_USER_ID")), "Discord bot settings",
         "see docs/INSTALL.md (Discord); without it, review clips in the dashboard", required=False)
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    line(free_gb > cfg.settings.storage.min_free_gb_alert, f"disk space: {free_gb:.0f} GB free",
         "free up space or lower storage.min_free_gb_alert", required=False)
    typer.echo("\nAccounts (each asked once, read-only)")
    for ok, text, fix in health.accounts(cfg):
        line(ok, text, fix, required=False)
    if (path := cfg.path("clipforge.db")).exists():
        typer.echo("\nWaiting for you")
        db = Database(path)
        for ok, text, fix in health.work(db):
            line(ok, text, fix, required=False)
        missed = len(Posting(cfg, db).missed())
        line(not missed, f"approved clips that were never uploaded: {missed}", "run: clipforge upload", required=False)
    return all(must)


@app.command()
def doctor() -> None:
    """Check that everything ClipForge needs is installed and configured."""
    ok = run_checks()
    typer.echo("\nAll required checks passed. 'skip' lines are optional features, or things to look at." if ok
               else "\nFix the FAIL lines above, then run this again.")
    raise typer.Exit(0 if ok else 1)


@app.command()
def setup() -> None:
    """First-run setup: install ffmpeg if missing and write the .env file."""
    if not ff.have("ffmpeg") and platform.system() == "Windows" and shutil.which("winget"):
        if typer.confirm("ffmpeg is not installed. Install it now with winget?", default=True):
            subprocess.run(["winget", "install", "--id", "Gyan.FFmpeg", "-e",
                            "--accept-source-agreements", "--accept-package-agreements"])
            typer.echo("ffmpeg installed. Close this terminal, open a new one and run `clipforge setup` again.")
            raise typer.Exit()

    env_path = ROOT / ".env"
    current = dict(get_config().env)
    typer.echo("Enter each value (see docs/INSTALL.md). Press Enter to keep the current one.\n")
    for key, label in ENV_KEYS:
        shown = "set" if current.get(key) else "empty"
        value = typer.prompt(f"{label} [{shown}]", default="", show_default=False).strip()
        if value:
            current[key] = value
    current.setdefault("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    env_path.write_text("".join(f"{k}={v}\n" for k, v in current.items()), encoding="utf-8")
    typer.echo(f"\nSaved {env_path}\n")
    get_config.cache_clear()
    run_checks()


@app.command()
def start() -> None:
    """Start watching streams and making clips. Stop with Ctrl+C."""
    cfg = get_config()
    disable_console_quick_edit()
    setup_logging(cfg.path("logs"))
    from .supervisor import Supervisor

    try:
        asyncio.run(Supervisor(cfg).run())
    except KeyboardInterrupt:
        typer.echo("Stopped.")


@app.command()
def replay(
    source: str = typer.Argument(..., help="A video file, or a VOD URL to download with yt-dlp."),
    streamer: str = typer.Option("Streamer", help="Name used in titles."),
    chat: Path = typer.Option(None, help="Chat log (TwitchDownloader JSON)."),
    top: int = typer.Option(8, help="How many clips to make."),
    category: str = typer.Option("", help="Game or category, e.g. 'Grand Theft Auto VI'."),
    force: bool = typer.Option(False, help="Render every detected moment, even low scores."),
    start: str = typer.Option("", "--from", help="With a URL: download only from this time, e.g. 1:02:00."),
    end: str = typer.Option("", "--to", help="With a URL: and only up to this time."),
    popular: int = typer.Option(0, help="With a URL: only the N moments viewers replayed or clipped most."),
) -> None:
    """Clip a recorded video with the same pipeline as live mode."""
    cfg = get_config()
    setup_logging(cfg.path("logs"))
    from .old_videos import popular as liked
    from .db import Database
    from .old_videos.replay import replay_file

    remote = source.startswith(("http://", "https://"))
    if (start or end or popular) and not remote:
        raise typer.BadParameter("--from, --to and --popular need a URL")
    if popular:
        moments = asyncio.run(liked.find(source, cfg, popular))
        typer.echo("\n".join(f"  {int(m['at']) // 60}:{int(m['at']) % 60:02d}  {m['why']}" for m in moments)
                   or "Nobody can say which parts were liked: no replay data or viewer clips for this video.")
        if moments:
            _show_clips(asyncio.run(liked.clip_popular(source, moments, cfg, Database(cfg.path("clipforge.db")),
                                                       streamer=streamer, category=category)))
        return

    if remote:
        typer.echo("Downloading the VOD..." if not (start or end) else "Downloading that part...")
        try:
            video = liked.download(source, cfg.path("vods"), liked.seconds(start) if start else None,
                                   liked.seconds(end) if end else None)
        except (RuntimeError, ValueError) as exc:
            typer.echo(str(exc))
            raise typer.Exit(1)
    else:
        video = Path(source)
        if not video.exists():
            typer.echo(f"File not found: {video}")
            raise typer.Exit(1)

    db = Database(cfg.path("clipforge.db"))
    clips = asyncio.run(replay_file(video, cfg, db, streamer=streamer, chat_path=chat, top=top,
                                    category=category, force=force))
    _show_clips(clips)


def _show_clips(clips: list[dict]) -> None:
    """List the clips that were made."""
    typer.echo(f"\n{len(clips)} clips made:")
    for clip in clips:
        typer.echo(f"  [{clip['score']:.0f}] {clip['title']}\n        {clip['file_path']}")


@app.command()
def label(port: int = typer.Option(8001, help="Local port for the page.")) -> None:
    """Open the labeling page: watch moments and mark them good, bad or skip."""
    import threading
    import webbrowser

    import uvicorn
    from fastapi import FastAPI

    from .db import Database
    from .measure.label import label_router

    cfg = get_config()
    page = FastAPI(docs_url=None, redoc_url=None)
    page.include_router(label_router(Database(cfg.path("clipforge.db")), cfg))
    url = f"http://127.0.0.1:{port}/label"
    typer.echo(f"Labeling page: {url}  (Ctrl+C to stop; labels are saved as you go)")
    threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(page, host="127.0.0.1", port=port, log_level="warning")


@app.command("eval")
def eval_command(
    split: str = typer.Option("tune", help="'tune', 'mine' (clips you approved or rejected), or 'holdout' (only for a final check)."),
    max_cost: float = typer.Option(1.0, help="Refuse to start if the AI calls could cost more than this (USD)."),
    gate_only: bool = typer.Option(False, "--gate-only", help="Test only the free steps, without the AI."),
) -> None:
    """Measure precision and recall against your labels. Repeat runs are free."""
    from .db import Database
    from .measure.evaluate import report, report_mine, run_eval, run_mine
    from .measure.testset import keep_decided

    if split not in ("tune", "holdout", "mine"):
        raise typer.BadParameter("use tune, mine or holdout")
    cfg = get_config()
    setup_logging(cfg.path("logs"))
    if split == "mine":
        db = Database(cfg.path("clipforge.db"))
        keep_decided(cfg, db)
        typer.echo(report_mine(asyncio.run(run_mine(cfg, db, max_cost=max_cost))))
        return
    typer.echo(report(asyncio.run(run_eval(cfg, Database(cfg.path("clipforge.db")), split, max_cost=max_cost,
                                    gate_only=gate_only))))


@app.command()
def stats(days: float = typer.Option(14, help="How far back to count what happened to moments.")) -> None:
    """Show how many clips you approve, by score, kind and signals, and where moments get lost."""
    from .db import Database
    from .measure.stats import quality, report

    typer.echo(report(quality(Database(get_config().path("clipforge.db")), days)))


@app.command("framing")
def framing_command(only: list[str] = typer.Argument(None, help="Names of single moments; all when left out.")) -> None:
    """Render the 10 framing test moments, check them and make a contact sheet. Repeat runs are free."""
    from .db import Database
    from .measure.framing_set import run

    cfg = get_config()
    setup_logging(cfg.path("logs"))
    result = asyncio.run(run(cfg, Database(cfg.path("clipforge.db")), only or None))
    for r in result["rows"]:
        typer.echo(f"{'OK    ' if not r['problems'] else 'FAILED'} {r['name']:20} {r['layout']:14} {r['why']}"
                   + (f" | {', '.join(r['problems'])}" if r["problems"] else ""))
    u = result["usage"]
    typer.echo(f"{sum(not r['problems'] for r in result['rows'])} of {len(result['rows'])} pass. "
               f"{u['calls']} new AI calls, {u['cached']} from the cache.\n{result['sheet']}")


@app.command("samples")
def samples_command(only: list[str] = typer.Argument(None, help="Names of single moments; all when left out.")) -> None:
    """Make the sample clips with their posts, for the owner to judge. Repeat runs are free."""
    from .db import Database
    from .measure.framing_set import run

    cfg = get_config()
    setup_logging(cfg.path("logs"))
    result = asyncio.run(run(cfg, Database(cfg.path("clipforge.db")), only or None, "samples", "stage5"))
    typer.echo(f"{len(result['rows'])} samples, {sum(not r['problems'] for r in result['rows'])} pass the video check.\n"
               f"{result['posts']}\n{result['sheet']}")


@app.command("youtube-connect")
def youtube_connect() -> None:
    """Log in to YouTube once so approved clips upload automatically."""
    from .posting import youtube

    try:
        youtube.connect()
    except FileNotFoundError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1)
    typer.echo("YouTube connected. Clips you approve from now on upload while ClipForge is running.")
    _mention_missed()


@app.command("instagram-connect")
def instagram_connect() -> None:
    """Connect your Instagram professional account so approved clips post as Reels."""
    from .posting import instagram
    from .posting.bundle import PostError

    typer.echo("docs/INSTALL.md (Instagram Reels) says where to find these three. Nothing you type is shown.")
    app_id = typer.prompt("Meta app ID", hide_input=True)
    secret = typer.prompt("Meta app secret", hide_input=True)
    token = typer.prompt("User access token", hide_input=True)
    try:
        name = instagram.connect(app_id.strip(), secret.strip(), token.strip())
    except PostError as exc:
        typer.echo(f"{exc}. {exc.step}")
        raise typer.Exit(1)
    typer.echo(f"Instagram connected as {name}. Clips you approve from now on are posted while ClipForge is running.")
    _mention_missed()


def _mention_missed() -> None:
    """After connecting an account: clips approved before that do not go up by themselves."""
    from .db import Database
    from .posting.queue import Posting

    cfg = get_config()
    if n := len(Posting(cfg, Database(cfg.path("clipforge.db"))).missed()):
        typer.echo(f"{n} post(s) you approved earlier were never uploaded. To see and send them: clipforge upload")


@app.command()
def upload(
    clips: list[int] = typer.Argument(None, help="Clip numbers to upload. Leave out to see the list."),
    everything: bool = typer.Option(False, "--all", help="Upload every clip in the list."),
) -> None:
    """Upload clips you approved before the account was connected. Works without `clipforge start`."""
    from .db import Database
    from .posting.queue import NAMES, Posting

    cfg = get_config()
    setup_logging(cfg.path("logs"))
    db = Database(cfg.path("clipforge.db"))
    posting = Posting(cfg, db)
    missed = posting.missed()
    chosen = missed if everything else [m for m in missed if m["clip_id"] in (clips or [])]
    for clip_id in sorted(set(clips or []) - {m["clip_id"] for m in missed}):
        typer.echo(f"Clip {clip_id} is not in the list: not approved, already uploaded or queued, or its file is gone.")
    if not chosen:
        for m in missed:
            typer.echo(f"  {m['clip_id']:>4}  {NAMES[m['platform']]:10} {m['title']}")
        typer.echo("To send them: clipforge upload <numbers>, or clipforge upload --all" if missed
                   else "Nothing to upload: every approved clip went up, or no account is connected.")
        raise typer.Exit(1 if clips else 0)
    if posting.paused:
        typer.echo("Posting is paused. Switch it on in the dashboard or with `!resume posting`, then try again.")
        raise typer.Exit(1)

    for m in chosen:
        posting.send_missed(m["id"])
    done = True
    for m in chosen:
        where = f"Clip {m['clip_id']}, {NAMES[m['platform']]}"
        # The normal queue does the work, so a running ClipForge can share it: each
        # post is taken by one of the two, never by both.
        give_up = time.time() + 600
        while True:
            post = db.get("posts", m["id"])
            if post["status"] in ("uploading", "processing") and time.time() < give_up:
                posting.check_one(m["platform"])        # did the platform accept it?
                time.sleep(1)
            elif post["status"] != "queued" or not posting.run_one(m["platform"]):
                break
        ok = post["status"] == "posted"
        done = done and ok
        typer.echo(f"{where}: " + (f"uploaded as {post['privacy']}: {post['url']}" if ok else
                                   f"{post['status']}. {' '.join((post['error'] or 'It goes on while ClipForge runs.').split())}"))
    raise typer.Exit(0 if done else 1)


@app.command()
def longcut(streamer: str = typer.Argument(..., help="Streamer name, as in the watchlist.")) -> None:
    """Join a streamer's best clips from the last 24 hours into a 61 to 90 second video."""
    cfg = get_config()
    setup_logging(cfg.path("logs"))
    from .db import Database
    from .render.longcut import build_longcut

    clip = build_longcut(streamer, cfg, Database(cfg.path("clipforge.db")))
    typer.echo(f"Made: {clip['title']}\n  {clip['file_path']}" if clip
               else "Not enough clips for a 61 second cut.")


@watchlist_app.command("verify")
def watchlist_verify() -> None:
    """Check every priority-list handle exists and show who is live."""
    cfg = get_config()
    from .watch.live import LiveWatcher
    from .watch.platforms import youtube_status

    async def run() -> None:
        watcher = LiveWatcher(cfg)
        twitch_handles = [c.handle for s in cfg.watchlist for c in s.channels if c.platform == "twitch"]
        kick_handles = [c.handle for s in cfg.watchlist for c in s.channels if c.platform == "kick"]
        users, live, kick = {}, {}, {}
        if watcher.twitch.configured and twitch_handles:
            users = await watcher.twitch.users(twitch_handles)
            live = await watcher.twitch.streams_by_login(twitch_handles)
        if watcher.kick.configured and kick_handles:
            try:
                kick = await watcher.kick.channel_status(kick_handles)
            except Exception as exc:
                typer.echo(f"Kick check failed: {exc}")
        typer.echo(f"{'Streamer':<14}{'Platform':<10}{'Handle':<16}{'Found':<8}Live")
        for s in cfg.watchlist:
            for c in s.channels:
                h = c.handle.lower()
                if c.platform == "twitch":
                    found = "yes" if h in users else ("?" if not watcher.twitch.configured else "NO")
                    is_live = "LIVE: " + live[h].get("game_name", "") if h in live else "-"
                elif c.platform == "kick":
                    found = "yes" if h in kick else ("?" if not watcher.kick.configured else "NO")
                    is_live = "LIVE: " + kick[h]["category"] if kick.get(h, {}).get("is_live") else "-"
                else:
                    info = await youtube_status(c.handle)
                    found = "?"
                    is_live = "LIVE: " + info.get("title", "")[:40] if info.get("is_live") else "-"
                typer.echo(f"{s.name:<14}{c.platform:<10}{c.handle:<16}{found:<8}{is_live}")
        typer.echo("\n'?' means it could not be checked (keys missing, or YouTube, which is only "
                   "checked for live status). 'NO' means the handle was not found: fix config/watchlist.yaml.")

    asyncio.run(run())


if __name__ == "__main__":
    app()
