"""Plans the edit of a clip: which pieces of the snapshot play, in what order.

Three edits make a raw stream moment feel like a short:
- Jump cuts: pauses with no speech and quiet audio are removed, so the
  clip never sits on dead air.
- Cold open: the first second flashes the payoff (the punchline, the scream,
  the crash), then the clip plays from the setup. Viewers decide in about a
  second whether to keep watching, so they see why they should.
- Zoom on payoff: a quick punch-in when the payoff lands.

`plan_edit` is pure (no ffmpeg), so it is easy to test. The renderer turns the
pieces into one filter graph, and `map_words` moves caption timings onto the
edited timeline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..pipeline.transcribe import Word

ZOOM = 1.12
COLD_ZOOM = 1.1
PAD = 0.15                    # speech kept either side of a cut, so words are not clipped
PROTECT_BEFORE, PROTECT_AFTER = 1.0, 2.0
COLD_BEFORE, COLD_AFTER = 0.3, 1.5
MIN_SETUP_FOR_COLD = 6.0      # a cold open only helps when the payoff is not already near the start


@dataclass
class Piece:
    src_a: float              # snapshot seconds
    src_b: float
    zoom: float = 1.0
    source: str = "main"      # "main" plays in order, "cold" is the cold open

    @property
    def length(self) -> float:
        return self.src_b - self.src_a

    def to_dict(self) -> dict:
        return asdict(self)


def single_piece(start: float, end: float) -> list[Piece]:
    return [Piece(round(start, 3), round(end, 3))]


def _overlap(a0: float, a1: float, b0: float, b1: float) -> tuple[float, float] | None:
    lo, hi = max(a0, b0), min(a1, b1)
    return (lo, hi) if hi > lo else None


def find_cuts(start: float, end: float, words: list[Word], quiet: list[tuple[float, float]],
              *, min_pause: float, protect: tuple[float, float] | None = None) -> list[tuple[float, float]]:
    """Dead air inside [start, end]: gaps between words that are also quiet.
    Both conditions matter: a gap in speech can still be a loud reaction
    (a scream, an explosion), and quiet audio can hide soft speech."""
    inside = [w for w in words if w.end > start and w.start < end]
    gaps = [(a.end, b.start) for a, b in zip(inside, inside[1:]) if b.start - a.end >= min_pause]
    cuts = []
    for g0, g1 in gaps:
        for q0, q1 in quiet:
            hit = _overlap(g0, g1, q0, q1)
            if not hit or hit[1] - hit[0] < min_pause:
                continue
            c0, c1 = hit[0] + PAD, hit[1] - PAD
            if c1 - c0 < min_pause - 2 * PAD or c0 <= start or c1 >= end:
                continue
            if protect and _overlap(c0, c1, *protect):
                continue
            cuts.append((round(c0, 3), round(c1, 3)))
    return cuts


def plan_edit(start: float, end: float, words: list[Word], quiet: list[tuple[float, float]],
              payoff_s: float | None, *, jump_cuts: bool = True, cold_open: bool = True,
              zoom: bool = True, min_pause: float = 0.6, max_removed_share: float = 0.4,
              min_len: float = 8.0) -> list[Piece]:
    """Return the pieces to play, in order. Times are snapshot seconds."""
    if end - start <= 0:
        return []
    payoff = payoff_s if payoff_s is not None and start < payoff_s < end else None
    protect = (payoff - PROTECT_BEFORE, payoff + PROTECT_AFTER) if payoff is not None else None

    chosen: list[tuple[float, float]] = []
    if jump_cuts:
        budget = min((end - start) * max_removed_share, max(0.0, (end - start) - min_len))
        removed = 0.0
        # Longest pauses go first: they are the deadest air.
        for c0, c1 in sorted(find_cuts(start, end, words, quiet, min_pause=min_pause, protect=protect),
                             key=lambda c: c[0] - c[1]):
            if removed + (c1 - c0) > budget:
                continue
            chosen.append((c0, c1))
            removed += c1 - c0
        chosen.sort()

    pieces: list[Piece] = []
    cursor = start
    for c0, c1 in chosen:
        pieces.append(Piece(cursor, c0))
        cursor = c1
    pieces.append(Piece(cursor, end))

    if zoom and payoff is not None:
        z0, z1 = payoff - 0.15, payoff + 1.2
        split: list[Piece] = []
        for p in pieces:
            hit = _overlap(p.src_a, p.src_b, z0, z1)
            if not hit:
                split.append(p)
                continue
            for a, b, z in ((p.src_a, hit[0], 1.0), (hit[0], hit[1], ZOOM), (hit[1], p.src_b, 1.0)):
                if b - a >= 0.2:
                    split.append(Piece(a, b, z))
                elif split and b - a > 0:
                    split[-1].src_b = b       # too short to stand alone: fold into the previous piece
        pieces = split

    if cold_open and payoff is not None and payoff - start >= MIN_SETUP_FOR_COLD:
        pieces.insert(0, Piece(max(start, payoff - COLD_BEFORE), min(end, payoff + COLD_AFTER),
                               COLD_ZOOM, "cold"))

    return [Piece(round(p.src_a, 3), round(p.src_b, 3), p.zoom, p.source) for p in pieces if p.length >= 0.1]


def output_duration(pieces: list[Piece]) -> float:
    return round(sum(p.length for p in pieces), 3)


def map_words(words: list[Word], pieces: list[Piece]) -> list[Word]:
    """Words on the edited timeline (zero = first frame of the clip). A word
    cut by a piece edge keeps only the part that plays."""
    out: list[Word] = []
    offset = 0.0
    for p in pieces:
        for w in words:
            hit = _overlap(w.start, w.end, p.src_a, p.src_b)
            if hit and hit[1] - hit[0] >= 0.05:
                out.append(Word(w.w, round(hit[0] - p.src_a + offset, 3), round(hit[1] - p.src_a + offset, 3),
                                getattr(w, "prob", 1.0)))
        offset += p.length
    return out


def pieces_from_json(items: list[dict] | None) -> list[Piece] | None:
    if not items:
        return None
    return [Piece(float(i["src_a"]), float(i["src_b"]), float(i.get("zoom", 1.0)), i.get("source", "main"))
            for i in items]
