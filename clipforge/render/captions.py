"""Builds the on-screen text as an ASS subtitle file: word-by-word captions
with the current word highlighted, plus the hook card for the opening seconds.

Why ASS: ffmpeg burns it in with one filter, and it supports per-word colors,
outlines, boxes, fades and exact positions. The canvas is 1080x1920.
"""
from __future__ import annotations

import re

from ..pipeline.transcribe import Word

MAX_WORDS = 4
MAX_CHARS = 18
PAUSE_BREAK_S = 0.35
HOOK_SECONDS = 2.5
CONTEXT_SECONDS = 2.2

# Vertical positions (center of the text) per layout. Text stays out of the
# top 120px, the bottom 380px and the right 140px, where apps draw their UI.
CAPTION_Y = {"FACECAM_SPLIT": 700, "FACECAM_FIT": 760, "GAMEPLAY_BLUR": 1250, "FULLCAM": 1250}
HOOK_Y = {"FACECAM_SPLIT": 190, "FACECAM_FIT": 190, "GAMEPLAY_BLUR": 300, "FULLCAM": 260}


def ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    cs = int(round(seconds * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass_color(hex_color: str) -> str:
    """#RRGGBB -> ASS &HBBGGRR& (ASS stores colors blue-first)."""
    h = hex_color.lstrip("#")
    return f"&H{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def _escape(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def apply_glossary(words: list[Word], glossary: dict[str, str]) -> list[Word]:
    """Fix known mis-transcriptions, e.g. "kai sinat" -> "Kai Cenat".
    A multi-word match collapses into one word spanning the same time."""
    out = list(words)
    for wrong, right in glossary.items():
        parts = wrong.lower().split()
        i = 0
        while i <= len(out) - len(parts):
            window = [re.sub(r"[^\w]", "", w.w.lower()) for w in out[i:i + len(parts)]]
            if window == parts:
                out[i:i + len(parts)] = [Word(right, out[i].start, out[i + len(parts) - 1].end)]
            i += 1
    return out


def censor_word(text: str) -> str:
    bad = {"fuck", "shit", "bitch", "nigga", "ass", "dick", "pussy"}
    core = re.sub(r"[^\w]", "", text.lower())
    for b in bad:
        if core.startswith(b):
            return text[0] + "*" * (len(text) - 1)
    return text


def chunk_words(words: list[Word]) -> list[list[Word]]:
    """Group words into short on-screen chunks: at most 4 words or about 18
    characters, breaking at punctuation and pauses so chunks follow speech."""
    chunks: list[list[Word]] = []
    current: list[Word] = []
    for word in words:
        if current:
            prev = current[-1]
            length = sum(len(w.w) for w in current) + len(current) + len(word.w)
            if (len(current) >= MAX_WORDS or length > MAX_CHARS
                    or word.start - prev.end >= PAUSE_BREAK_S
                    or prev.w.endswith((".", "?", "!", ","))):
                chunks.append(current)
                current = []
        current.append(word)
    if current:
        chunks.append(current)
    return chunks


def build_ass(words: list[Word], *, clip_start: float, clip_end: float, layout: str,
              hook_text: str = "", context_text: str = "", font: str = "Arial Black", highlight: str = "#FFE600",
              censor: str = "none", glossary: dict[str, str] | None = None) -> str:
    """Return the full .ass file text. Word times are in snapshot seconds and
    are shifted so the clip starts at zero."""
    caption_y = CAPTION_Y.get(layout, 1250)
    hook_y = HOOK_Y.get(layout, 260)
    hi = ass_color(highlight)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},78,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,6,2,5,60,160,0,1
Style: Hook,{font},58,&H00000000,&H00000000,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,3,14,0,5,60,160,0,1
Style: Ctx,{font},40,&H00FFFFFF,&H00FFFFFF,&H00202020,&H00202020,-1,0,0,0,100,100,0,0,3,10,0,5,60,160,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = []
    duration = clip_end - clip_start

    if hook_text:
        text = _escape(hook_text.upper())
        lines.append(f"Dialogue: 2,{ass_time(0)},{ass_time(min(HOOK_SECONDS, duration))},Hook,,0,0,0,,"
                     f"{{\\pos(470,{hook_y})\\fad(0,200)}}{text}")

    if context_text and duration > HOOK_SECONDS + CONTEXT_SECONDS:
        # The context card takes the hook's place once the hook fades.
        t0 = HOOK_SECONDS + 0.1 if hook_text else 0.0
        lines.append(f"Dialogue: 2,{ass_time(t0)},{ass_time(t0 + CONTEXT_SECONDS)},Ctx,,0,0,0,,"
                     f"{{\\pos(470,{hook_y})\\fad(150,200)}}{_escape(context_text)}")

    in_clip = [Word(w.w, w.start - clip_start, w.end - clip_start)
               for w in words if w.end > clip_start and w.start < clip_end]
    in_clip = apply_glossary(in_clip, glossary or {})
    if censor == "asterisk":
        in_clip = [Word(censor_word(w.w), w.start, w.end) for w in in_clip]

    chunks = chunk_words(in_clip)
    for ci, chunk in enumerate(chunks):
        # A chunk stays up until the next chunk starts, capped so it does not linger.
        next_start = chunks[ci + 1][0].start if ci + 1 < len(chunks) else chunk[-1].end + 0.6
        chunk_end = min(next_start, chunk[-1].end + 0.8, duration)
        for wi, word in enumerate(chunk):
            start = max(0.0, word.start)
            end = chunk[wi + 1].start if wi + 1 < len(chunk) else chunk_end
            if end <= start:
                continue
            parts = []
            for wj, other in enumerate(chunk):
                token = _escape(other.w.upper())
                parts.append(f"{{\\c{hi}}}{token}{{\\c&HFFFFFF&}}" if wj == wi else token)
            # Pop-in on the first word of each chunk only.
            pop = "\\fscx90\\fscy90\\t(0,80,\\fscx100\\fscy100)" if wi == 0 else ""
            lines.append(f"Dialogue: 1,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,"
                         f"{{\\pos(470,{caption_y}){pop}}}{' '.join(parts)}")
    return header + "\n".join(lines) + "\n"
