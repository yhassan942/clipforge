"""Builds the on-screen text as an ASS subtitle file: word-by-word captions
with the current word highlighted, plus the hook card for the opening seconds.

Why ASS: ffmpeg burns it in with one filter, and it supports per-word colors,
outlines, boxes, fades and exact positions. The canvas is 1080x1920.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..pipeline.transcribe import Word
from .textfit import fit

MAX_WORDS = 4
MAX_CHARS = 18
MIN_SHOW_S = 0.5                # shorter than this is a flash: joined to the caption next to it
JOINED_WORDS, JOINED_CHARS = 6, 28      # what still fits on two lines at the full size
LINGER_S = 0.5                  # how long a caption stays after its last word
HOLD_S = 0.7                    # a caption with room stays at least this long
PAUSE_BREAK_S = 0.35
HOOK_SECONDS = 2.5
CONTEXT_SECONDS = 2.2

CENTER_X = 540
TOP_OF_SCREEN = 650             # facecam layouts: below the seam at y=640

# Instagram covers about the top 250px and the bottom 350px, so all text stays
# between y=250 and y=1570. The facecam layouts have the streamer's face in the
# top 640px, so their text starts below it.
CAPTION_Y = {"FACECAM_SPLIT": 745, "FACECAM_FIT": 760, "GAMEPLAY_BLUR": 1360, "FULLCAM": 1250}   # center
CARD_TOP = {"FACECAM_SPLIT": 660, "FACECAM_FIT": 660, "GAMEPLAY_BLUR": 270, "FULLCAM": 270}      # top edge
CAPTION_Y_UNDER_CARD = 920      # facecam layouts, while the hook or context card shows

SAFE_TOP, SAFE_BOTTOM = 250, 1570
CAP_HALF = 86                   # half the height of a two-line caption
CARD_ROOM = 150                 # height of a two-line hook

# (font size, outline or box padding) per style.
CAP, HOOK, CTX = (78, 8), (58, 14), (40, 10)


@dataclass(frozen=True)
class TextPlace:
    """Where the text goes on the screen, in pixels from the top."""

    caption_y: int                  # center of the captions
    card_top: int                   # top edge of the hook and context cards
    caption_y_under_card: int       # captions while a card shows


def place_text(layout: str, keep_clear: list[tuple[float, float]] | None = None) -> TextPlace:
    """Where the text goes so that it covers no face. `keep_clear` holds the top
    and bottom (pixels) of what must not be covered. With no free place the
    layout's usual one is used, and the render check says so."""
    usual_cap, usual_card = CAPTION_Y.get(layout, 1250), CARD_TOP.get(layout, 270)
    facecam = layout.startswith("FACECAM")
    under = CAPTION_Y_UNDER_CARD if facecam else usual_cap
    busy = [(a - 10, b + 10) for a, b in keep_clear or []]

    def free(top: float, bottom: float, also: list[tuple[float, float]] = []) -> bool:
        """Does a stretch of the screen touch nothing that must stay visible?"""
        return all(bottom <= a or top >= b for a, b in busy + also)

    def pick(usual: int, before: int, after: int, also: list[tuple[float, float]] = []) -> int | None:
        """The free place nearest to the usual one. The text spans y-before to y+after."""
        top = TOP_OF_SCREEN if facecam else SAFE_TOP
        for y in sorted(range(top + before + 10, SAFE_BOTTOM - after + 1, 10), key=lambda y: abs(y - usual)):
            if free(y - before, y + after, also):
                return y
        return None

    cap = usual_cap if free(usual_cap - CAP_HALF, usual_cap + CAP_HALF) else pick(usual_cap, CAP_HALF, CAP_HALF)
    cap = usual_cap if cap is None else cap
    taken = [] if facecam else [(cap - CAP_HALF, cap + CAP_HALF)]
    card = usual_card if free(usual_card, usual_card + CARD_ROOM, taken) else pick(usual_card, 0, CARD_ROOM, taken)
    card = usual_card if card is None else card
    if facecam:
        spot = [(card, card + CARD_ROOM)]
        if not free(under - CAP_HALF, under + CAP_HALF, spot):
            under = pick(under, CAP_HALF, CAP_HALF, spot) or under
    else:
        under = cap
    return TextPlace(cap, card, under)


def ass_time(seconds: float) -> str:
    """Seconds as the subtitle format writes them: h:mm:ss.cc."""
    seconds = max(0.0, seconds)
    cs = int(round(seconds * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass_color(hex_color: str) -> str:
    """#RRGGBB -> ASS &HBBGGRR& (ASS stores colors blue-first)."""
    h = hex_color.lstrip("#")
    return f"&H{h[4:6]}{h[2:4]}{h[0:2]}&".upper()


def _escape(text: str) -> str:
    """Take out the signs that mean something in the subtitle format."""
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
                tail = re.search(r"[^\w]*$", out[i + len(parts) - 1].w)[0]
                out[i:i + len(parts)] = [Word(right + tail, out[i].start, out[i + len(parts) - 1].end)]
            i += 1
    return out


def censor_word(text: str) -> str:
    """A swear word as its first letter and stars."""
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


def clear_words(words: list[Word], min_prob: float) -> list[Word]:
    """Without the words the transcriber was only guessing at: a missing word is
    not noticed, a wrong one is. A clip saved before confidence was kept shows all."""
    return [w for w in words if w.prob >= min_prob]


def readable_chunks(words: list[Word]) -> list[list[Word]]:
    """`chunk_words`, with captions that would only flash by joined to a
    neighbour. Never across a pause, so no word shows before it is said."""
    chunks = chunk_words(words)

    def shown(i: int) -> float:
        """How long caption `i` stays on the screen."""
        return chunks[i + 1][0].start - chunks[i][0].start if i + 1 < len(chunks) else HOLD_S

    def joins(i: int) -> bool:
        """Can chunks i and i+1 be one caption?"""
        if i < 0 or i + 1 >= len(chunks) or chunks[i + 1][0].start - chunks[i][-1].end >= PAUSE_BREAK_S:
            return False
        both = chunks[i] + chunks[i + 1]
        return len(both) <= JOINED_WORDS and sum(len(w.w) for w in both) + len(both) - 1 <= JOINED_CHARS

    i = 0
    while i < len(chunks):
        if shown(i) < MIN_SHOW_S:
            # The one before when it ends mid-sentence, else the one after.
            options = [k for k in (i - 1, i) if joins(k)]
            if options:
                k = min(options, key=lambda k: chunks[k][-1].w.endswith((".", "?", "!")))
                chunks[k:k + 2] = [chunks[k] + chunks[k + 1]]
                i = k
                continue
        i += 1
    return chunks


def _join(tokens: list[str], split: int | None) -> str:
    """Tokens as one line, or two with a hard break (\\N) before `split`."""
    return " ".join(tokens) if split is None else " ".join(tokens[:split]) + "\\N" + " ".join(tokens[split:])


def _card(text: str, font: str, style: tuple[int, int], top: int) -> tuple[str, str]:
    """Position, size and wrapped text of a hook or context card."""
    base, pad = style
    tokens = text.split()
    size, split = fit(tokens, font, base, pad)
    y = top + pad + size * (2 if split else 1) // 2
    return f"\\pos({CENTER_X},{y})\\fs{size}", _join(tokens, split)


def build_ass(words: list[Word], *, clip_start: float, clip_end: float, layout: str,
              hook_text: str = "", context_text: str = "", font: str = "Arial Black", highlight: str = "#FFE600",
              censor: str = "none", glossary: dict[str, str] | None = None, place: TextPlace | None = None,
              min_prob: float = 0.0) -> str:
    """Return the full .ass file text. Word times are in snapshot seconds and
    are shifted so the clip starts at zero."""
    place = place or place_text(layout)
    caption_y, card_top = place.caption_y, place.card_top
    card_end = 0.0      # when the last card disappears
    hi = ass_color(highlight)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{CAP[0]},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,6,2,5,60,160,0,1
Style: Hook,{font},{HOOK[0]},&H00000000,&H00000000,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,3,14,0,5,60,160,0,1
Style: Ctx,{font},{CTX[0]},&H00FFFFFF,&H00FFFFFF,&H00202020,&H00202020,-1,0,0,0,100,100,0,0,3,10,0,5,60,160,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = []
    duration = clip_end - clip_start

    if hook_text.strip():
        tags, text = _card(_escape(hook_text.upper()), font, HOOK, card_top)
        card_end = min(HOOK_SECONDS, duration)
        lines.append(f"Dialogue: 2,{ass_time(0)},{ass_time(min(HOOK_SECONDS, duration))},Hook,,0,0,0,,"
                     f"{{{tags}\\fad(0,200)}}{text}")

    if context_text.strip() and duration > HOOK_SECONDS + CONTEXT_SECONDS:
        # The context card takes the hook's place once the hook fades.
        t0 = HOOK_SECONDS + 0.1 if hook_text.strip() else 0.0
        tags, text = _card(_escape(context_text), font, CTX, card_top)
        card_end = t0 + CONTEXT_SECONDS
        lines.append(f"Dialogue: 2,{ass_time(t0)},{ass_time(t0 + CONTEXT_SECONDS)},Ctx,,0,0,0,,"
                     f"{{{tags}\\fad(150,200)}}{text}")

    in_clip = [Word(w.w, w.start - clip_start, w.end - clip_start, w.prob)
               for w in words if w.end > clip_start and w.start < clip_end]
    in_clip = clear_words(apply_glossary(in_clip, glossary or {}), min_prob)
    if censor == "asterisk":
        in_clip = [Word(censor_word(w.w), w.start, w.end, w.prob) for w in in_clip]

    chunks = readable_chunks(in_clip)
    for ci, chunk in enumerate(chunks):
        # A chunk stays up until the next chunk starts, capped so it does not linger.
        next_start = chunks[ci + 1][0].start if ci + 1 < len(chunks) else duration
        chunk_end = min(next_start, max(chunk[-1].end + LINGER_S, chunk[0].start + HOLD_S), duration)
        size, split = fit([_escape(w.w.upper()) for w in chunk], font, *CAP)
        # Decided per chunk, so a caption never jumps while it is being read.
        under_card = layout.startswith("FACECAM") and max(0.0, chunk[0].start) < card_end
        y = place.caption_y_under_card if under_card else caption_y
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
                         f"{{\\pos({CENTER_X},{y})\\fs{size}{pop}}}{_join(parts, split)}")
    return header + "\n".join(lines) + "\n"
