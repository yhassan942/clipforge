"""Flags footage that tends to make boring clips: frozen or black screens,
loading screens, menus, long cinematics and an away-from-keyboard streamer.

Flags lower the score and show as a note. They never block a clip.
"""
from __future__ import annotations

import numpy as np

from .transcribe import Word

FLAG_PENALTY = 15


def check_quality(frames: np.ndarray, words: list[Word], start: float, end: float) -> list[str]:
    """`frames` is a stack of small grayscale frames at 1 fps covering the
    clip window (shape: n, height, width)."""
    flags: list[str] = []
    duration = max(end - start, 0.1)
    speech = sum(min(w.end, end) - max(w.start, start) for w in words if w.end > start and w.start < end)
    speech_ratio = speech / duration

    if len(frames) >= 3:
        frames = frames.astype(np.float32)
        motion = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
        low_motion_ratio = float((motion < 0.6).mean())
        dark_ratio = float((frames.mean(axis=(1, 2)) < 16).mean())
        if low_motion_ratio > 0.4 or dark_ratio > 0.4:
            flags.append("static_or_black")
        elif low_motion_ratio > 0.25 and speech_ratio < 0.5:
            flags.append("loading_or_menu")

        # Letterbox: black bars across the top and bottom tenth of the frame.
        band = max(1, frames.shape[1] // 10)
        bars = (frames[:, :band, :].mean(axis=(1, 2)) < 12) & (frames[:, -band:, :].mean(axis=(1, 2)) < 12)
        if float(bars.mean()) > 0.5:
            flags.append("letterbox")

        if duration >= 20 and speech_ratio < 0.02 and low_motion_ratio > 0.25:
            flags.append("afk")
    return flags
