"""Checks what the AI editor claims against the footage, for free.

The editor must back a "keep" with an exact quote and its time, or with a frame
it was shown. A made-up quote means it did not understand the moment.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .transcribe import Word

QUOTE_NEAR_S = 4.0
QUOTE_MATCH = 0.8          # Whisper and the editor may differ by a letter or a small word
FRAME_NEAR_S = 0.6


def _tokens(text: str) -> list[str]:
    """The words of a text, for comparing quotes."""
    return re.findall(r"[^\W_]+", text.lower().replace("’", "'").replace("'", ""))


def quote_ok(quote: str, at: float | None, words: list[Word]) -> bool:
    """The quote is in the transcript, close to the time given."""
    want = _tokens(quote)
    if not want or at is None:
        return False
    said = [(t, w.start) for w in words for t in _tokens(w.w)]
    n = len(want)
    for i in range(len(said) - n + 1):
        chunk = said[i:i + n]
        if chunk[0][1] - QUOTE_NEAR_S <= at <= chunk[-1][1] + QUOTE_NEAR_S:
            if SequenceMatcher(None, " ".join(want), " ".join(t for t, _ in chunk)).ratio() >= QUOTE_MATCH:
                return True
    return False


def frame_ok(at: float | None, visible: str, frame_times: list[float]) -> bool:
    """The frame was really sent, and the editor says what is in it."""
    return at is not None and len(_tokens(visible)) >= 3 and any(abs(at - t) <= FRAME_NEAR_S for t in frame_times)


def check(quote: str, quote_s: float | None, frame_s: float | None, visible: str, words: list[Word],
          frame_times: list[float]) -> str:
    """"" when the proof holds, else why not."""
    if quote_ok(quote, quote_s, words) or frame_ok(frame_s, visible, frame_times):
        return ""
    if quote.strip():
        return f'the quote "{quote.strip()[:80]}" is not in the transcript near {quote_s}s'
    return "no quote or frame backs this up"
