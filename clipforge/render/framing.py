"""Makes sure the vertical crop shows what matters.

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
