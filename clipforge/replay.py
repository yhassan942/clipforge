"""Runs the detector and clip pipeline over a recorded video.

Two uses: testing without waiting for a live stream, and clipping a VOD you
missed. It uses the same signals, detector and pipeline as live mode. Because
the whole file is available, the threshold is calibrated on the full video.
"""
from __future__ import annotations

import time
from pathlib import Path

from .chat import load_chat_file
from .config import Config
from .db import Database
from .detect import MomentDetector, MomentTrigger, calibrate_threshold
from .pipeline.process import MomentJob, process_moment
from .pipeline.rank import NotJudged
from .signals import SignalEngine
from .util import ffmpeg as ff
from .util.log import get_logger

log = get_logger("replay")


def find_moments(video: Path, chat: list[tuple[float, str]], cfg: Config,
                 min_age_s: int | None = None) -> tuple[list[MomentTrigger], SignalEngine]:
    """Compute signals for the whole file and return every trigger, in time order."""
    d = cfg.settings.detection
    engine = SignalEngine(cfg.hype_tokens, d.weights, d.baseline_window_s, has_chat=bool(chat))
    audio = ff.audio_loudness_per_second(video)
    motion = ff.motion_per_second(video)
    engine.add_audio(0, audio)
    engine.add_motion(0, motion)
    for ts, text in chat:
        engine.add_chat(ts, text)
    n = max(len(audio), len(motion))
    hype = [engine.hype(sec) for sec in range(n)]
    threshold = calibrate_threshold(hype, d.default_threshold, d.max_triggers_per_hour)
    age = d.min_session_age_s if min_age_s is None else min_age_s
    detector = MomentDetector(threshold, d.settle_seconds, d.cooldown_seconds, min(age, n // 4))
    triggers: list[MomentTrigger] = []
    for sec in range(n):
        chat_z, audio_z, motion_z = engine.z_scores(sec)
        trigger = detector.on_tick(sec, hype[sec], {"chat_z": chat_z, "audio_z": audio_z, "motion_z": motion_z})
        if trigger:
            triggers.append(trigger)
    log.info("%d moments found in %ds of video (threshold %.1f)", len(triggers), n, threshold)
    return triggers, engine


async def replay_file(video: Path, cfg: Config, db: Database, *, streamer: str, chat_path: Path | None = None,
                      top: int = 10, category: str = "", platform: str = "file",
                      force: bool = False) -> list[dict]:
    """Clip the `top` strongest moments of a video file. Returns the clip rows."""
    chat = load_chat_file(chat_path) if chat_path else []
    triggers, engine = find_moments(video, chat, cfg)
    triggers = sorted(triggers, key=lambda t: -t.peak_value)[:top]
    c = cfg.settings.clip
    clips: list[dict] = []
    for i, trig in enumerate(sorted(triggers, key=lambda t: t.peak_ts)):
        t0 = max(0.0, trig.peak_ts - c.pre_roll_s)
        snap = cfg.path("snapshots", f"{video.stem}_{trig.peak_ts}.mp4")
        ff.cut(video, snap, t0, c.pre_roll_s + c.post_roll_s)
        comp = trig.components
        job = MomentJob(
            streamer=streamer, platform=platform, handle=video.stem, snapshot_path=snap,
            peak_offset_s=trig.peak_ts - t0, category=category, stream_title=video.stem,
            hype_peak=trig.peak_value, chat_z=comp.get("chat_z", 0), audio_z=comp.get("audio_z", 0),
            motion_z=comp.get("motion_z", 0),
            chat_sample=engine.chat.timeline(t0, trig.peak_ts + c.post_roll_s, t0),
            # Distinct fake timestamps keep each clip in its own output folder.
            moment_ts=time.time() + i, reason="replay", force=force)
        try:
            clip = await process_moment(job, cfg, db)
        except NotJudged as exc:
            log.warning("moment at %ds not rendered, the AI editor gave no verdict: %s", trig.peak_ts, exc)
            continue
        if clip:
            clips.append(clip)
    return clips
