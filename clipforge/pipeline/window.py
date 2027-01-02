"""Chooses exactly where a clip starts and ends inside the snapshot.

This is most of what makes a clip watchable: start right before the action
with just enough setup to understand it, and end right after the reaction.
"""
from __future__ import annotations

from .transcribe import Word

SENTENCE_GAP_S = 0.6
SENTENCE_END = (".", "?", "!")


def sentence_starts(words: list[Word]) -> list[float]:
    """Times where a new sentence begins: after end punctuation or a pause."""
    starts: list[float] = []
    for i, word in enumerate(words):
        if i == 0:
            starts.append(word.start)
            continue
        prev = words[i - 1]
        if prev.w.endswith(SENTENCE_END) or word.start - prev.end >= SENTENCE_GAP_S:
            starts.append(word.start)
    return starts


def refine_window(peak_s: float, snapshot_dur: float, words: list[Word], *,
                  min_len: float = 12, max_len: float = 45, target_len: float = 25,
                  max_setup_s: float = 20) -> tuple[float, float, str]:
    """Return (start, end, reason) in snapshot seconds.

    End: 1.5 to 4 seconds after the peak, on the end of a word, so the
    reaction lands and the clip does not trail into dead air.
    Start: the beginning of a sentence close to `target_len` before the end,
    never more than `max_setup_s` before the peak and never mid-word.
    """
    reason: list[str] = []

    # End: the last word that finishes between peak+1.5s and peak+4s.
    end = min(peak_s + 2.5, snapshot_dur)
    word_ends = [w.end for w in words if peak_s + 1.5 <= w.end <= peak_s + 4.0]
    if word_ends:
        end = min(max(word_ends) + 0.25, snapshot_dur)
        reason.append("end on word")
    else:
        reason.append("end at peak+2.5s")

    # Start: a sentence start near the ideal point, inside the allowed range.
    ideal_start = end - target_len
    earliest = max(0.0, peak_s - max_setup_s, end - max_len)
    latest = max(earliest, min(peak_s - 4.0, end - min_len))
    candidates = [s for s in sentence_starts(words) if earliest <= s <= latest]
    if candidates:
        start = min(candidates, key=lambda s: abs(s - ideal_start))
        start = max(0.0, start - 0.15)
        reason.append("start on sentence")
    else:
        start = max(earliest, min(ideal_start, latest))
        # Avoid starting in the middle of a word.
        for word in words:
            if word.start < start < word.end:
                start = max(0.0, word.start - 0.1)
                break
        reason.append("start by length")

    # Enforce the length limits last.
    if end - start < min_len:
        start = max(0.0, end - min_len)
        if end - start < min_len:
            end = min(snapshot_dur, start + min_len)
    if end - start > max_len:
        start = end - max_len
    return round(start, 2), round(end, 2), ", ".join(reason)


def full_thought(start: float, end: float, words: list[Word], duration: float, *, payoff: float | None = None,
                 min_len: float = 8, max_len: float = 55, reach_s: float = 5.0) -> tuple[float, float] | None:
    """Move a cut to the nearest place where nobody is mid-sentence. None when
    there is no such place within `reach_s`.

    Only words count: a cut in silence is always clean, so a clip may end on
    the reaction or the play itself.
    """
    if not words:
        return (round(start, 2), round(end, 2)) if end - start >= min_len else None
    begins, ends = sentence_starts(words), []
    for i, w in enumerate(words):
        if i + 1 == len(words) or words[i + 1].start in begins:
            ends.append(w.end)
    # One sentence spans begins[k]..ends[k]; a point outside all of them is silence.
    sentences = list(zip(begins, ends))

    def silent(t: float) -> bool:
        """Is nobody in the middle of a sentence here?"""
        return not any(a - 0.05 < t < b + 0.05 for a, b in sentences)

    lead = [start] if silent(start) else []
    lead += [max(0.0, a - 0.12) for a in begins if abs(a - start) <= reach_s]
    tail = [end] if silent(end) or end >= duration and words[-1].end <= duration - 0.05 else []
    for k, b in enumerate(ends):
        if abs(b - end) <= reach_s:
            following = begins[k + 1] if k + 1 < len(begins) else duration
            tail.append(min(b + 0.35, max(b, following - 0.02), duration))
    best = None
    for a in lead:
        for b in tail:
            inside = payoff is None or a <= payoff <= b
            if inside and min_len <= b - a <= max_len:
                cost = abs(a - start) + abs(b - end)
                if best is None or cost < best[0]:
                    best = (cost, a, b)
    return (round(best[1], 2), round(best[2], 2)) if best else None
