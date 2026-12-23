"""Describes the sound at a moment in words, because the AI editor gets stills
and text and cannot hear. Uses the loudness already measured every second."""
from __future__ import annotations

import statistics

from .transcribe import Word

LOUD_DB = 6.0


def describe(audio: dict[int, float], peak: float, words: list[Word], history_s: int = 300) -> str:
    """One or two sentences, or "" when nothing was measured. `audio` is dB per
    second and `words` are on the same clock."""
    p = int(peak)
    normal = [audio[s] for s in range(p - history_s, p - 10) if s in audio]
    near = [s for s in range(p - 6, p + 9) if s in audio]
    if len(normal) < 20 or not near:
        return ""
    usual = statistics.median(normal)
    top = max(near, key=lambda s: audio[s])
    rise = audio[top] - usual
    if rise < LOUD_DB:
        return f"No loud moment: the sound stays close to this streamer's normal level (at most {max(rise, 0):.0f} dB above)."
    first = last = top
    while audio.get(first - 1, usual) >= usual + LOUD_DB and top - first < 30:
        first -= 1
    while audio.get(last + 1, usual) >= usual + LOUD_DB and last - top < 30:
        last += 1
    before = [audio[s] for s in range(top - 3, top) if s in audio]
    sudden = bool(before) and audio[top] - min(before) >= LOUD_DB
    seconds = last - first + 1
    n = sum(1 for w in words if w.end > first and w.start < last + 1)
    speech = ("mostly noise with few or no words (a scream, laugh, crash, music or game sound)" if n / seconds < 0.7
              else "someone is talking or shouting words during it")
    return (f"{'Much' if rise >= 12 else 'Clearly'} louder than this streamer's normal: {rise:.0f} dB above, "
            f"{'sudden' if sudden else 'building up'}, lasting about {seconds} s, {speech}.")
