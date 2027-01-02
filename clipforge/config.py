"""Loads and validates every config file in one place.

Why one module: every other part of the tool asks `get_config()` for settings,
so there is exactly one place where a typo in a YAML file gets caught.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ROOT = Path(os.environ.get("CLIPFORGE_HOME", Path.cwd()))
CONFIG_DIR = ROOT / "config"


class BufferCfg(BaseModel):
    """How streams are recorded: length of the pieces, and how many are kept."""

    segment_seconds: int = 10
    ring_segments: int = 90
    disk_dir: str = "data/buffers"
    max_height: int = 1080


class DetectionCfg(BaseModel):
    """When a peak counts as a possible moment."""

    baseline_window_s: int = 300
    weights: dict[str, float] = {"chat": 0.5, "audio": 0.3, "motion": 0.2}
    default_threshold: float = 3.0
    settle_seconds: int = 6
    cooldown_seconds: int = 90
    min_session_age_s: int = 120
    max_triggers_per_hour: int = 6
    min_reaction_share: float = 0.25   # chat-only spikes need this share of reaction messages
    min_gap_seconds: int = 60          # never clip the same stream twice within this window


class ClipCfg(BaseModel):
    """How much footage is saved around a moment, and how long clips are."""

    pre_roll_s: float = 45
    post_roll_s: float = 12
    min_len_s: float = 8
    max_len_s: float = 55
    target_len_s: float = 25


class SignalsCfg(BaseModel):
    """Evidence a moment is worth clipping. Chat speed alone never is."""
    viewer_clips: bool = True          # poll Twitch for clips viewers made
    viewer_clip_poll_s: int = 30
    viewer_clip_consensus: int = 2     # this many viewer clips close together = strong evidence
    evidence_wait_s: int = 25          # wait this long after a peak for reactions to land
    min_signals: int = 2               # groups (streamer, audience, screen) that must agree
    early_viewer_clips: int = 3        # with no usual rate yet, a burst needs this many viewer clips...
    viewers_per_clip: int = 10_000     # ...or one per this many viewers, if that is more
    sustain_s: int = 5                 # voice and chat are averaged over this long
    reaction_window_s: int = 10        # look for reactions this long before and after the peak
    live_transcript: bool = True       # transcribe every segment to hear the streamer react
    voice_z: float = 2.5
    chat_z: float = 2.0
    motion_z: float = 4.0


class EditCfg(BaseModel):
    """Cuts, cold open and zoom."""

    jump_cuts: bool = True             # remove dead air
    cold_open: bool = True             # flash the payoff first, when it is visual and spoils nothing
    zoom_on_payoff: bool = True
    min_pause_s: float = 0.6
    max_removed_share: float = 0.4
    cut_fillers: bool = True           # remove "um", "uh" and restarted phrases
    dip_db: float = 10.0               # a filler is only cut where the sound is this far under the speech around it
    max_still_s: float = 5.0           # change the zoom a little when nothing else has changed for this long (0 = never)


class PipelineCfg(BaseModel):
    """Waiting and time limits of the clip queue."""

    max_job_age_minutes: int = 15      # a moment older than this is stale, skip it (and say so)
    job_timeout_s: int = 300           # a single clip job that runs longer is abandoned
    thread_pool: int = 48
    hold_retry_s: float = 60           # wait between tries for a moment the AI could not judge
    resume_minutes: float = Field(240, ge=0)   # after a restart, waiting moments up to this old are still done (0 = none)


class TranscribeCfg(BaseModel):
    """Which Whisper model is used."""

    model_gpu: str = "large-v3-turbo"
    compute_type_gpu: str = "int8_float16"
    fallback_model_gpu: str = "distil-large-v3"
    model_cpu: str = "small"
    language: str = "auto"


class RankCfg(BaseModel):
    """The AI: model, limits and the score a clip needs."""

    provider: str = "deepseek"
    model: str = "deepseek-flash"
    temperature: float = 0.0           # the same moment gets the same verdict
    max_tokens: int = 1400
    triage_max_tokens: int = 350
    min_score_to_render: float = 60    # computed from the ratings: 45% payoff, 30% hook, 25% standalone
    contact_sheet: bool = False        # one 3x3 picture instead of separate frames
    judge_thinks: bool = False         # let the judge reason before it answers: slower, more tokens
    min_payoff: float = 5              # each rating (0 to 10) has its own minimum
    min_hook: float = 4
    min_standalone: float = 4
    min_stands_alone: float = 7        # funny and drama: five checks of 0 to 2 points
    timeout_s: float = 20
    daily_cost_cap_usd: float = 3.0
    send_frames: bool = True           # show the editor 8 stills from the moment
    skip_kinds: list[Literal["funny", "rage", "drama", "skill", "other"]] = []   # kinds of moment never made into clips


class RenderCfg(BaseModel):
    """Size, quality and sound level of the finished video."""

    width: int = 1080
    height: int = 1920
    max_fps: int = 60
    encoder: str = "auto"
    cq: int = 21
    loudness_lufs: float = -14
    preview_width: int = 720
    preview_max_mb: float = 8
    caption_font: str = "Arial Black"
    caption_highlight: str = "#FFE600"
    censor: str = "none"
    min_word_prob: float = 0.15        # words the transcriber was less sure of than this are left out of captions


class WorkersCfg(BaseModel):
    """How much happens at the same time. Set from the graphics card unless you choose."""

    gpu_transcribe_workers: int = 1
    max_concurrent_nvenc: int = 2
    max_concurrent_channels: int = 8


class StorageCfg(BaseModel):
    """Where files go and how much disk they may use."""

    data_dir: str = "data"
    max_total_gb: float = 150
    keep_decided: bool = True          # keep a small copy of the footage of clips you judged, for `clipforge eval --split mine`
    min_free_gb_alert: float = 75


class ApprovalCfg(BaseModel):
    """How long a clip waits for your decision."""

    expire_minutes: int = 720


class PublishCfg(BaseModel):
    """Where approved clips go, and the rules for auto-post."""

    youtube_auto: bool = True          # upload approved clips when YouTube is connected
    youtube_privacy: Literal["public", "unlisted", "private"] = "public"
    instagram_auto: bool = True        # post approved clips when Instagram is connected
    max_tries: int = 4
    # Hashtags for reach. TikTok and Instagram allow 5 in all, so these share them
    # with the streamer's tag and what the clip is about.
    reach_tags: dict[str, list[str]] = {
        "tiktok": ["#fyp", "#viral"], "instagram": ["#explorepage", "#viral"],
        "youtube": ["#shorts", "#fyp", "#viral", "#foryou", "#trending", "#streamer"]}
    # Auto-post mode is switched on in the dashboard or Discord, never here.
    auto_min_score: float = 85
    auto_window: int = 30              # auto-posts stay private until auto_needed of the
    auto_needed: int = 27              # last auto_window clips at that score were approved,
    auto_floor: float = 0.8            # and go private again below this share
    # Only for posts made without the owner. 0 = no limit.
    auto_per_day: dict[str, int] = {"youtube": 6, "instagram": 6}
    auto_gap_minutes: float = Field(60, ge=0)
    dashboard_port: int = 8000


class Settings(BaseModel):
    """All of config/settings.yaml. Anything left out there gets the value written here."""

    hardware_profile: str = "auto"
    buffer: BufferCfg = BufferCfg()
    detection: DetectionCfg = DetectionCfg()
    clip: ClipCfg = ClipCfg()
    signals: SignalsCfg = SignalsCfg()
    edit: EditCfg = EditCfg()
    pipeline: PipelineCfg = PipelineCfg()
    transcribe: TranscribeCfg = TranscribeCfg()
    rank: RankCfg = RankCfg()
    render: RenderCfg = RenderCfg()
    workers: WorkersCfg = WorkersCfg()
    storage: StorageCfg = StorageCfg()
    approval: ApprovalCfg = ApprovalCfg()
    publish: PublishCfg = PublishCfg()


class ChannelCfg(BaseModel):
    """One channel of a streamer."""

    platform: str
    handle: str


class StreamerCfg(BaseModel):
    """One streamer in config/watchlist.yaml."""

    name: str
    priority: int = 2
    channels: list[ChannelCfg]
    categories: list[str] = []
    title_keywords: list[str] = []
    threshold: float | None = None
    credit_format: str | None = None
    blocked: bool = False


class DiscoveryCategory(BaseModel):
    """A game or category to look for streams in."""

    name: str
    platforms: list[str] = ["twitch"]
    weight: float = 1.0
    min_viewers: int = 3000


class DiscoveryCfg(BaseModel):
    """config/discovery.yaml: finding streams that are not on the watchlist."""

    enabled: bool = True
    categories: list[DiscoveryCategory] = []
    exclude_categories: list[str] = []
    refresh_minutes: int = 5
    breakout: dict[str, float] = {"viewer_growth_pct_15min": 40, "min_viewers": 1000}
    max_discovered_slots: int = 6
    min_hold_minutes: int = 20
    languages: list[str] = ["en"]
    exclude_handles: list[str] = []


# GPU-dependent values per hardware profile, chosen by VRAM. Whisper and the
# NVENC encoder share the card, so smaller cards get a quantized model, one
# transcription worker and fewer channels. "cpu" covers machines without an
# NVIDIA GPU (Apple Silicon, AMD, integrated graphics): whisper runs on the
# CPU and renders use libx264.
HARDWARE_PROFILES: dict[str, dict] = {
    "gpu-small": {   # under 6 GB
        "transcribe": {"model_gpu": "large-v3-turbo", "compute_type_gpu": "int8_float16"},
        "workers": {"gpu_transcribe_workers": 1, "max_concurrent_nvenc": 1, "max_concurrent_channels": 4},
    },
    "gpu-8gb": {     # 6 to 12 GB
        "transcribe": {"model_gpu": "large-v3-turbo", "compute_type_gpu": "int8_float16"},
        "workers": {"gpu_transcribe_workers": 1, "max_concurrent_nvenc": 2, "max_concurrent_channels": 8},
    },
    "gpu-16gb": {    # 12 to 20 GB
        "transcribe": {"model_gpu": "large-v3-turbo", "compute_type_gpu": "float16"},
        "workers": {"gpu_transcribe_workers": 2, "max_concurrent_nvenc": 3, "max_concurrent_channels": 10},
    },
    "gpu-24gb": {    # 20 GB and up
        "transcribe": {"model_gpu": "large-v3", "compute_type_gpu": "float16"},
        "workers": {"gpu_transcribe_workers": 3, "max_concurrent_nvenc": 3, "max_concurrent_channels": 12},
    },
    "cpu": {
        "workers": {"gpu_transcribe_workers": 1, "max_concurrent_nvenc": 1, "max_concurrent_channels": 2},
    },
}
# Short names for long category names, used in titles and hashtags.
SHORT_NAMES = {"grand theft auto vi": "GTA 6", "grand theft auto v": "GTA 5", "counter-strike": "CS2",
               "call of duty: warzone": "Warzone", "league of legends": "LoL"}
SHORT_TAGS = {"#grandtheftautovi": "#gta6", "#grandtheftautov": "#gta5", "#counterstrike": "#cs2",
              "#callofdutywarzone": "#warzone", "#leagueoflegends": "#lol"}

PROFILE_ALIASES = {"8gb": "gpu-8gb", "16gb": "gpu-16gb", "24gb": "gpu-24gb", "small": "gpu-small"}


def profile_for_vram(vram_mb: int) -> str:
    """Which set of limits fits this much graphics memory."""
    if vram_mb >= 20000:
        return "gpu-24gb"
    if vram_mb >= 12000:
        return "gpu-16gb"
    if vram_mb >= 6000:
        return "gpu-8gb"
    return "gpu-small"


class Config(BaseModel):
    """Every config file and the keys from .env, in one object."""

    settings: Settings
    watchlist: list[StreamerCfg]
    discovery: DiscoveryCfg
    hype_tokens: dict[str, float]
    category_hints: dict[str, str]
    glossary: dict[str, str]
    env: dict[str, str] = Field(default_factory=dict)

    def path(self, *parts: str) -> Path:
        """Absolute path under the data directory."""
        p = ROOT / self.settings.storage.data_dir
        for part in parts:
            p = p / part
        return p


def _load_yaml(name: str, default):
    """Read a file from config/, or return the default when it is missing or empty."""
    path = CONFIG_DIR / name
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or default


def _load_env() -> dict[str, str]:
    """The keys from .env. They are never logged."""
    # Read .env without overriding variables already set in the real environment.
    env: dict[str, str] = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                env[key.strip()] = value.strip().strip('"').strip("'")
    for key in list(env) + [
        "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "TWITCH_CLIENT_ID", "TWITCH_CLIENT_SECRET",
        "KICK_CLIENT_ID", "KICK_CLIENT_SECRET", "DISCORD_BOT_TOKEN",
        "DISCORD_APPROVAL_CHANNEL_ID", "DISCORD_OWNER_USER_ID",
    ]:
        if os.environ.get(key):
            env[key] = os.environ[key]
    env.setdefault("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    return env


def detect_hardware_profile() -> str:
    """Pick a profile from the GPU's VRAM, read from nvidia-smi."""
    import shutil
    import subprocess

    if not shutil.which("nvidia-smi"):
        return "cpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        vram_mb = int(out[0])
    except Exception:
        return "cpu"
    return profile_for_vram(vram_mb)


def apply_profile(settings: Settings, explicit: dict | None = None) -> Settings:
    """Fill in the GPU-dependent values. A value written in settings.yaml
    always wins over the profile."""
    profile = settings.hardware_profile
    if profile == "auto":
        profile = detect_hardware_profile()
    profile = PROFILE_ALIASES.get(profile, profile)
    data = settings.model_dump()
    explicit = explicit or {}
    for section, values in HARDWARE_PROFILES.get(profile, {}).items():
        mine = explicit.get(section) or {}
        data[section].update({k: v for k, v in values.items() if k not in mine})
    data["hardware_profile"] = profile
    return Settings(**data)


@lru_cache(maxsize=1)
def get_config() -> Config:
    """The configuration, read once. Restart the app to see changes."""
    raw = _load_yaml("settings.yaml", {})
    settings = apply_profile(Settings(**raw), raw)
    return Config(
        settings=settings,
        watchlist=[StreamerCfg(**s) for s in _load_yaml("watchlist.yaml", [])],
        discovery=DiscoveryCfg(**_load_yaml("discovery.yaml", {})),
        hype_tokens={str(k): float(v) for k, v in _load_yaml("hype_tokens.yaml", {}).items()},
        category_hints=_load_yaml("category_hints.yaml", {"default": "funny moments"}),
        glossary=_load_yaml("glossary.yaml", {}),
        env=_load_env(),
    )
