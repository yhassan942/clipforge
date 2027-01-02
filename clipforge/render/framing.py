"""Makes sure the vertical crop shows what matters.

`plan_framing` puts it together: which layout, where the crop sits, and which
part of the screen must stay visible. It uses the AI's note on what matters
(pipeline/look.py) when there is one, else where the picture moves. When the
answer does not fit the crop, or nothing is clear, the whole screen shows.

Two checks run on small grayscale frames from the final cut:

- `content_box`: finds empty bars around the picture (black or any flat
  color, like a 4:3 game or a screen-share window inside a 16:9 stream) so
  they are cropped away before the layout, and the real picture fills more
  of the phone screen.
- `needs_full_view`: decides whether cropping to the middle of the screen
  would cut off something the viewer needs, like a screen share, a browser,
  a video or a tweet the streamer is reading. Those get the whole screen
  fitted to the width instead of a center crop. Gameplay and cameras keep
  the center crop, which fills the screen.

The AI editor, when it sees the frames, makes the second call itself; the
heuristic here is the fallback when it cannot.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Box = tuple[float, float, float, float]       # x, y, w, h as fractions of the frame
FULL: Box = (0.0, 0.0, 1.0, 1.0)

FLAT_SPATIAL = 4.0      # a bar is one flat color down its length...
FLAT_TEMPORAL = 3.0     # ...and does not change over the clip
MIN_BAR = 0.02          # ignore bars thinner than 2% (compression noise at the edge)
MAX_BAR = 0.35          # never crop more than 35% from one side


def _flat(lines: np.ndarray) -> np.ndarray:
    """lines: (n_frames, n_lines, length), NaN where masked. True per line
    when the line is one flat color in every frame and the same color across
    frames."""
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            spatial = np.nan_to_num(np.nanstd(lines, axis=2), nan=0.0).max(axis=0)
            temporal = np.nan_to_num(np.nanstd(np.nanmean(lines, axis=2), axis=0), nan=0.0)
    return (spatial < FLAT_SPATIAL) & (temporal < FLAT_TEMPORAL)


def _bar(flags: np.ndarray) -> int:
    """How many rows or columns from the edge are empty."""
    n = 0
    for f in flags:
        if not f:
            break
        n += 1
    return n


def content_box(frames: np.ndarray, ignore: Box | None = None) -> Box:
    """The part of the frame with picture in it. frames: (n, h, w) uint8.
    `ignore` (the facecam, shown on its own in facecam layouts) does not
    count as picture, so a cam parked in a black bar does not keep the bar."""
    if frames.ndim != 3 or len(frames) == 0:
        return FULL
    f = frames.astype(np.float32)
    _, h, w = f.shape
    if ignore:
        ix, iy, iw, ih = ignore
        f[:, int(iy * h): int(np.ceil((iy + ih) * h)), int(ix * w): int(np.ceil((ix + iw) * w))] = np.nan
    cols = _flat(np.transpose(f, (0, 2, 1)))      # (n, w, h)
    rows = _flat(f)                                # (n, h, w)
    left, right = _bar(cols), _bar(cols[::-1])
    top, bottom = _bar(rows), _bar(rows[::-1])

    def keep(n: int, size: int) -> int:
        """Ignore bars that are too thin or too thick to be real."""
        share = n / size
        return n if MIN_BAR <= share <= MAX_BAR else 0

    left, right = keep(left, w), keep(right, w)
    top, bottom = keep(top, h), keep(bottom, h)
    if left + right >= w * 0.6 or top + bottom >= h * 0.6:
        return FULL                                # mostly flat: a loading or black screen, leave it
    if not (left or right or top or bottom):
        return FULL
    return (left / w, top / h, (w - left - right) / w, (h - top - bottom) / h)


def crop_fraction(layout: str, content_w: float, content_h: float) -> float:
    """Share of the content's width a layout's center crop keeps."""
    if layout == "FACECAM_SPLIT":
        return min(1.0, content_h * 1080 / 1280 / content_w)
    if layout == "FULLCAM":
        return min(1.0, content_h * 1080 / 1920 / content_w)
    return 1.0


def needs_full_view(frames: np.ndarray, box: Box, layout: str) -> bool:
    """True when the center crop of `layout` would cut off still, detailed
    content (text, UI, a window) at the sides. Gameplay moves; a page being
    read does not, and it is full of sharp edges."""
    # Only the facecam split is checked: there a center slice of the screen is
    # what shows, so a screen share loses its sides. A fullscreen camera is the
    # content itself, and its still room background would look like a page.
    if layout != "FACECAM_SPLIT" or frames.ndim != 3 or len(frames) < 2:
        return False
    n, h, w = frames.shape
    x, y, bw, bh = box
    f = frames[:, int(y * h): int((y + bh) * h), int(x * w): int((x + bw) * w)].astype(np.float32)
    if f.shape[1] < 8 or f.shape[2] < 8:
        return False
    ch, cw = f.shape[1], f.shape[2]
    keep = crop_fraction(layout, cw, ch)
    if keep >= 0.95:
        return False
    lo, hi = int(cw * (0.5 - keep / 2)), int(cw * (0.5 + keep / 2))

    edges = (np.abs(np.diff(f, axis=2))[:, :-1, :] > 40) | (np.abs(np.diff(f, axis=1))[:, :, :-1] > 40)
    change = np.abs(np.diff(f, axis=0)).mean(axis=0)[:-1, :-1]      # per pixel, over the clip
    density = edges.mean(axis=0)                                     # per pixel
    still_detail = density * (change < 6)
    sides = np.concatenate([still_detail[:, :lo], still_detail[:, hi:]], axis=1)
    if sides.size == 0:
        return False
    # A page of text has edges on a large share of its pixels, and stays put.
    return float(sides.mean()) > 0.07


def remap_face(face_box: Box | None, box: Box) -> Box | None:
    """A facecam box from the full frame, in the coordinates of `box`."""
    if face_box is None or box == FULL:
        return face_box
    fx, fy, fw, fh = face_box
    x, y, bw, bh = box
    nx, ny = (fx - x) / bw, (fy - y) / bh
    nw, nh = fw / bw, fh / bh
    nx, ny = min(max(nx, 0.0), 1.0), min(max(ny, 0.0), 1.0)
    return (nx, ny, min(nw, 1.0 - nx), min(nh, 1.0 - ny))


MARGIN = 0.02            # room kept either side of a measured face; the note's columns are already rounded outward
MIN_MOTION_SHARE = 0.6   # the crop must hold this much of the movement, or it is not where the action is


def motion_columns(frames: np.ndarray, box: Box = FULL, ignore: Box | None = None) -> np.ndarray:
    """How much each column of the picture changes over the clip, left to right.
    The facecam (`ignore`) has its own place in the layout, so it does not count."""
    if frames.ndim != 3 or len(frames) < 2:
        return np.zeros(0)
    _, h, w = frames.shape
    change = np.abs(np.diff(frames.astype(np.float32), axis=0))
    change = np.where(change > 12, change, 0).mean(axis=0)      # small changes are compression noise
    if ignore:
        x, y, bw, bh = ignore
        change[int(y * h): int(np.ceil((y + bh) * h)), int(x * w): int(np.ceil((x + bw) * w))] = 0
    x, y, bw, bh = box
    return change[int(y * h): int((y + bh) * h), int(x * w): int((x + bw) * w)].sum(axis=0)


def crop_center(keep: float, motion: np.ndarray, need: tuple[float, float] | None = None) -> tuple[float, float]:
    """(center of the crop, share of the movement it holds), as fractions of the
    picture's width. `need` (left, right) always stays inside the crop."""
    lo, hi = keep / 2, 1 - keep / 2
    if need:
        lo, hi = max(lo, min(hi, need[1] - keep / 2)), min(hi, max(lo, need[0] + keep / 2))
        lo, hi = min(lo, hi), max(lo, hi)
    aim = (need[0] + need[1]) / 2 if need else 0.5
    total = float(motion.sum()) if len(motion) else 0.0
    if total <= 0:
        return min(max(aim, lo), hi), 1.0
    sums = np.concatenate([[0.0], np.cumsum(motion)]) / total
    at = np.linspace(0, 1, len(sums))
    best = None
    for c in np.linspace(lo, hi, 41):
        held = float(np.interp(c + keep / 2, at, sums) - np.interp(c - keep / 2, at, sums))
        rating = held - 0.15 * abs(c - aim)         # equal movement: stay near the middle of what matters
        if best is None or rating > best[0]:
            best = (rating, float(c), held)
    return best[1], best[2]


@dataclass
class Framing:
    """The chosen layout, where to crop, and who decided it."""

    layout: str
    content: Box = FULL
    crop_x: float | None = None                 # center of the crop, as a fraction of the content's width
    need: tuple[float, float] | None = None     # left and right of what must show, as fractions of the full frame
    by: str = "auto"                            # who decided: "note", "editor", "auto", "safe"
    why: str = ""

    @property
    def full(self) -> bool:
        """Is the whole picture shown, with nothing cropped off?"""
        return self.layout in ("FACECAM_FIT", "GAMEPLAY_BLUR")

    def to_dict(self) -> dict:
        """As it is saved in the database."""
        return {"crop_x": self.crop_x, "need": list(self.need) if self.need else None, "by": self.by, "why": self.why}


def _inside(need: tuple[float, float], box: Box) -> tuple[float, float]:
    """A left and right of the full frame, on the content's own scale."""
    return tuple(min(1.0, max(0.0, (v - box[0]) / box[2])) for v in need)


def plan_framing(frames: np.ndarray, face, *, note: dict | None = None, editor: str = "") -> Framing:
    """`face` is a FaceResult, `note` the AI's answer on what must stay visible,
    `editor` the judge's "full" or "center", used when there is no note."""
    cam = face.box if face.kind == "box" else None
    box = content_box(frames, ignore=cam)
    n, h, w = frames.shape if frames.ndim == 3 else (0, 9, 16)
    need = tuple(note["need"]) if note and note.get("need") else None
    by = "note" if note else "auto"

    def whole(why: str, by: str = by) -> Framing:
        """Show everything, because of `why`."""
        return Framing("FACECAM_FIT" if cam else "GAMEPLAY_BLUR", box, None, need, by, why)

    if face.kind == "none":
        return whole("no webcam found")
    if face.kind == "box":
        if note and note.get("camera") in ("full", "mixed"):
            return Framing("GAMEPLAY_BLUR", box, None, need, by, "the camera fills the screen in part of the clip")
        keep = crop_fraction("FACECAM_SPLIT", box[2] * w, box[3] * h)
        motion = motion_columns(frames, box, cam)
        if need:
            left, right = _inside(need, box)
            if right - left > keep and box[3] < 1:
                # Cutting off bars above or below makes the crop narrower. Keep them if that makes it fit.
                taller = (box[0], 0.0, box[2], 1.0)
                if right - left <= (wider := crop_fraction("FACECAM_SPLIT", box[2] * w, h)):
                    box, keep = taller, wider
                    motion = motion_columns(frames, box, cam)
            if right - left > keep:
                return whole("what matters is wider than the crop")
            x, _ = crop_center(keep, motion, (left, right))
            return Framing("FACECAM_SPLIT", box, x, need, by, "crop placed on what matters")
        if editor == "full":
            return whole("the editor asked for the whole screen", "editor")
        if needs_full_view(frames, box, "FACECAM_SPLIT"):
            return whole("text or a page at the sides")
        x, held = crop_center(keep, motion)
        if held < MIN_MOTION_SHARE:
            return whole("the action is wider than the crop")
        return Framing("FACECAM_SPLIT", box, x, None, by, "crop placed on the movement")

    # A camera that fills the screen: keep every main face, and what the note names.
    keep = crop_fraction("FULLCAM", box[2] * w, box[3] * h) * box[2]
    half = max(face.spread, face.face[2] if face.face else 0.0) / 2
    left, right = face.face_cx - half, face.face_cx + half
    if editor == "full" and not note:
        return whole("the editor asked for the whole screen", "editor")
    if need and note.get("camera") != "full":
        return whole("not sure the camera fills the screen")
    if note and note.get("alone"):
        need = None                     # shoulders and hands may leave the frame, his face may not
    if need:
        left, right = min(left, need[0]), max(right, need[1])
    if right - left > keep - 2 * MARGIN:
        return whole("the people are wider apart than the crop")
    x = min(max((left + right) / 2, box[0] + keep / 2), box[0] + box[2] - keep / 2)
    return Framing("FULLCAM", box, (x - box[0]) / box[2], need or (left, right), by, "crop placed on the streamer")
