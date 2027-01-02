"""Plans the edit of a clip: which pieces of the snapshot play, in what order.

Three edits make a raw stream moment feel like a short:
- Jump cuts: pauses with no speech and quiet audio are removed, so the
  clip never sits on dead air.
- Fillers and restarts: "um", "uh" and "I'm not I'm not going" lose the part
  that says nothing, only where the sound dips so the cut cannot be heard.
- Cold open: the first second flashes the payoff (the punchline, the scream,
  the crash), then the clip plays from the setup. Viewers decide in about a
  second whether to keep watching, so they see why they should.
- Zoom on payoff: a quick punch-in when the payoff lands.
- Beats: when nothing has changed on screen for a few seconds, a small change
  of zoom at the end of a sentence. Three styles, so clips do not all look the
  same; the same clip always gets the same one.

`plan_edit` is pure (no ffmpeg), so it is easy to test. The renderer turns the
pieces into one filter graph, and `map_words` moves caption timings onto the
edited timeline.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from ..pipeline.transcribe import Word

ZOOM = 1.12
COLD_ZOOM = 1.1
PAD = 0.15                    # speech kept either side of a cut, so words are not clipped
PROTECT_BEFORE, PROTECT_AFTER = 1.0, 2.0
COLD_BEFORE, COLD_AFTER = 0.3, 1.5
MIN_BEAT = 1.6                # no two changes closer together than this
# Zoom levels to step through, one per beat. Never as close as the payoff zoom.
STYLES = {"in_out": (1.06, 1.0), "steps": (1.04, 1.08, 1.0), "late": (1.0, 1.07, 1.0, 1.05)}
# "Hmm", "oh" and "ah" are left out: those are reactions.
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm"}
# Repeating one of these is a stutter. "No no", "go go", "chat, chat" are meant,
# and "you you" or "that that" can be correct.
STUTTERS = {"i", "i'm", "a", "an", "the", "and", "but", "to", "of", "in", "my", "he", "she", "it", "it's", "we", "they",
            "he's", "she's", "they're", "we're", "if", "is", "was", "so", "or", "for", "with", "at", "that's"}
# Nobody finishes a thought on one of these, so a phrase that does was broken off.
UNFINISHED = {"a", "an", "the", "and", "but", "to", "of", "my", "is", "was", "if", "or", "for", "with", "at", "i", "i'm"}
RESTART_GAP_S = 0.5
MIN_PLAYED = 0.35             # less of a word than this is not a word any more
DIP_REACH = 0.08              # how far a cut may move to land where the sound dips
MIN_SETUP_FOR_COLD = 6.0      # a cold open only helps when the payoff is not already near the start


@dataclass
class Piece:
    """One stretch of the footage that plays without a cut."""

    src_a: float              # snapshot seconds
    src_b: float
    zoom: float = 1.0
    source: str = "main"      # "main" plays in order, "cold" is the cold open

    @property
    def length(self) -> float:
        """How long it plays."""
        return self.src_b - self.src_a

    def to_dict(self) -> dict:
        """As it is saved in the database."""
        return asdict(self)


def single_piece(start: float, end: float) -> list[Piece]:
    """A plan without any cuts."""
    return [Piece(round(start, 3), round(end, 3))]


def _overlap(a0: float, a1: float, b0: float, b1: float) -> tuple[float, float] | None:
    """Where two stretches overlap, or None."""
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


def _plain(word: str) -> str:
    """A word without punctuation, in lower case."""
    return re.sub(r"[^\w']", "", word.lower().replace("’", "'"))


def wasted_words(words: list[Word]) -> list[tuple[int, int]]:
    """(first, after last) of every run of words that says nothing: fillers, and
    the first try of a phrase that is started again."""
    plain = [_plain(w.w) for w in words]
    ends = [w.w.rstrip().endswith((".", "?", "!")) for w in words]
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(words):
        if plain[i] in FILLERS:
            out.append((i, i + 1))
            i += 1
            continue
        if re.search(r"\w[-–—]$", words[i].w) and i + 1 < len(words) and plain[i + 1].startswith(plain[i]) \
                and words[i + 1].start - words[i].end < RESTART_GAP_S:
            out.append((i, i + 1))      # "wh- what"
            i += 1
            continue
        for n in (3, 2, 1):
            a, b = plain[i:i + n], plain[i + n:i + 2 * n]
            if len(b) < n or a != b or not all(a) or any(ends[i:i + n]) \
                    or words[i + n].start - words[i + n - 1].end >= RESTART_GAP_S:
                continue                # a full stop or a pause between them: said twice on purpose
            if n == 1:
                if a[0] not in STUTTERS:
                    continue
            elif len(set(a)) == 1 or a[0] not in STUTTERS:
                continue
            elif a[-1] not in UNFINISHED:
                # "I can't, I can't." is a reaction. "I'm not I'm not going" is a restart.
                after = i + 2 * n
                goes_on = after < len(words) and not ends[after - 1] and words[after].start - words[after - 1].end < RESTART_GAP_S
                if not goes_on or plain[after:after + n] == a or plain[max(0, i - n):i] == a:
                    continue
            out.append((i, i + n))
            i += n
            break
        else:
            i += 1
    return out


def find_fillers(start: float, end: float, words: list[Word], dips: list[tuple[float, float]],
                 *, protect: tuple[float, float] | None = None) -> list[tuple[float, float]]:
    """Cuts for the wasted words inside [start, end]. Both sides of a cut must
    land in a dip in the sound (`dips`), or it would be heard; if not, it stays."""
    def dip_near(t: float) -> float | None:
        """The quiet spot nearest to `t`, where a cut cannot be heard."""
        # Inside the dip, not on its edge, where the sound is still falling or already rising.
        spots = [min(max(t, a + min(0.03, (b - a) / 2)), b - min(0.03, (b - a) / 2))
                 for a, b in dips if a - DIP_REACH <= t <= b + DIP_REACH]
        return min(spots, key=lambda s: abs(s - t), default=None)

    inside = [w for w in words if w.end > start and w.start < end]
    cuts = []
    for i, j in wasted_words(inside):
        if j >= len(inside):
            continue                    # nothing follows: the end of the clip is chosen elsewhere
        c0, c1 = dip_near(inside[i].start), dip_near(inside[j].start)
        if c0 is None or c1 is None or c1 - c0 < 0.1 or c0 <= start + 0.3 or c1 >= end - 0.3:
            continue
        if protect and _overlap(c0, c1, *protect):
            continue
        cuts.append((round(c0, 3), round(c1, 3)))
    return cuts


def plan_edit(start: float, end: float, words: list[Word], quiet: list[tuple[float, float]],
              payoff_s: float | None, *, jump_cuts: bool = True, cold_open: bool = True,
              zoom: bool = True, min_pause: float = 0.6, max_removed_share: float = 0.4,
              min_len: float = 8.0, dips: list[tuple[float, float]] | None = None) -> list[Piece]:
    """Return the pieces to play, in order. Times are snapshot seconds. `dips`
    are short dips in the sound; without them no filler words are cut."""
    if end - start <= 0:
        return []
    payoff = payoff_s if payoff_s is not None and start < payoff_s < end else None
    protect = (payoff - PROTECT_BEFORE, payoff + PROTECT_AFTER) if payoff is not None else None

    chosen: list[tuple[float, float]] = []
    budget = min((end - start) * max_removed_share, max(0.0, (end - start) - min_len))
    removed = 0.0
    if jump_cuts:
        # Longest pauses go first: they are the deadest air.
        for c0, c1 in sorted(find_cuts(start, end, words, quiet, min_pause=min_pause, protect=protect),
                             key=lambda c: c[0] - c[1]):
            if removed + (c1 - c0) > budget:
                continue
            chosen.append((c0, c1))
            removed += c1 - c0
    for c0, c1 in find_fillers(start, end, words, dips or [], protect=protect):
        # Joined with a cut it touches, so no sliver of sound is left between them.
        near = [c for c in chosen if c[0] - 0.1 <= c1 and c0 <= c[1] + 0.1]
        whole = (min([c0] + [c[0] for c in near]), max([c1] + [c[1] for c in near]))
        extra = whole[1] - whole[0] - sum(b - a for a, b in near)
        if removed + extra > budget:
            continue
        chosen = [c for c in chosen if c not in near] + [whole]
        removed += extra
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


def pick_style(seed: str) -> str:
    """Which editing style a clip gets. The same clip always gets the same one."""
    return list(STYLES)[sum(seed.encode()) % len(STYLES)]


def add_beats(pieces: list[Piece], words: list[Word], *, max_still: float, style: str = "in_out",
              max_zoom: float = 1.08) -> list[Piece]:
    """Split stretches where nothing changes for `max_still` seconds, at the end
    of a sentence or in a pause, and change the zoom a little there. The zooms
    already in the plan stay as they are. Plays the same footage in the same order."""
    levels = [min(z, max_zoom) for z in STYLES[style]]
    if max_still <= 0 or max(levels) <= 1.001:
        return pieces
    # A change right after a word ends, best after a sentence, else in the longest pause.
    breaks = [(b.start - a.end + (2.0 if a.w.rstrip().endswith((".", "?", "!")) else 0.0), (a.end + b.start) / 2)
              for a, b in zip(words, words[1:]) if b.start >= a.end]
    out: list[Piece] = []
    step, zoom, still = 0, 1.0, 0.0            # still: seconds since the picture last changed
    for p in pieces:
        if p.source != "main" or p.zoom > 1.001:
            out.append(p)
            still, zoom = 0.0, 1.0
            continue
        cursor = p.src_a
        if out and out[-1].source == "main":
            still = 0.0                         # a cut or a zoom just changed the picture
        while p.src_b - cursor + still > max_still:
            lo, hi = cursor + max(0.0, MIN_BEAT - still), min(cursor + max_still - still, p.src_b - 0.8)
            if hi <= lo:
                break
            good = [(w, t) for w, t in breaks if lo <= t <= hi]
            at = max(good)[1] if good else hi
            out.append(Piece(round(cursor, 3), round(at, 3), zoom))
            nxt = levels[step % len(levels)]
            step += 1
            if abs(nxt - zoom) < 0.01:          # it has to look different
                nxt = levels[step % len(levels)]
                step += 1
            cursor, zoom, still = at, nxt, 0.0
        out.append(Piece(round(cursor, 3), p.src_b, zoom))
        still += p.src_b - cursor
    return [p for p in out if p.length >= 0.1]


def output_duration(pieces: list[Piece]) -> float:
    """How long the finished clip is."""
    return round(sum(p.length for p in pieces), 3)


def map_words(words: list[Word], pieces: list[Piece]) -> list[Word]:
    """Words on the edited timeline (zero = first frame of the clip). A word cut
    by a piece edge keeps only the part that plays, and is left out when little
    of it does. A word running across two pieces with nothing cut between them
    is still one word."""
    heard: list[list] = []          # [word, start, end, snapshot second where it stopped]
    offset = 0.0
    for k, p in enumerate(pieces):
        plays_on = k > 0 and pieces[k - 1].source == p.source and abs(pieces[k - 1].src_b - p.src_a) < 0.002
        carried = {id(h[0]): h for h in heard if h[3] == pieces[k - 1].src_b} if plays_on else {}
        for w in words:
            tiny = w.end - w.start < 0.05       # hardly any length: still a word that was said
            hit = _overlap(w.start, w.start + 0.05 if tiny else w.end, p.src_a, p.src_b)
            if not hit or (tiny and w.start < p.src_a):
                continue
            start, end = hit[0] - p.src_a + offset, hit[1] - p.src_a + offset
            if id(w) in carried:
                carried[id(w)][2:] = [end, hit[1]]
            else:
                heard.append([w, start, end, hit[1]])
        offset += p.length
    return [Word(w.w, round(a, 3), round(b, 3), w.prob) for w, a, b, _ in heard
            if w.end - w.start < 0.05 or b - a >= max(0.05, MIN_PLAYED * (w.end - w.start)) - 1e-6]


def pieces_from_json(items: list[dict] | None) -> list[Piece] | None:
    """A saved edit plan, or None when there is none."""
    if not items:
        return None
    return [Piece(float(i["src_a"]), float(i["src_b"]), float(i.get("zoom", 1.0)), i.get("source", "main"))
            for i in items]
