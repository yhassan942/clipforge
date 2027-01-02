"""Looks at every finished clip before it is sent: is the text inside the
frame and off the faces, is the streamer's face there, is anything important
cropped off, does the picture move and is there sound.

Picture and sound are compared with the source, so a clip of a paused screen
is not blamed on the render.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..util import ffmpeg as ff
from .captions import SAFE_BOTTOM, SAFE_TOP
from .facecam import FaceResult, find_faces, main_faces, sample_frames
from .render import TOP_H
from .textfit import text_width

Px = tuple[float, float, float, float]      # x, y, w, h in output pixels
STILL = 0.35            # gray levels: less change than this between samples is a still picture
MAX_FROZEN_S = 2.0      # longer than the source stands still by this much is a frozen render
SILENT_DB = -45.0
_LINE = re.compile(r"^Dialogue: \d+,([\d:.]+),([\d:.]+),(\w+),[^,]*,\d+,\d+,\d+,[^,]*,(.*)$")


def _seconds(stamp: str) -> float:
    """The subtitle format's time as seconds."""
    h, m, s = stamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def text_boxes(ass: str) -> list[tuple[float, float, Px]]:
    """(start, end, box) of every line of on-screen text, measured with the real font."""
    fonts = {m[1]: (m[2], float(m[3])) for m in
             re.finditer(r"^Style: (\w+),([^,]+),[\d.]+,(?:[^,]*,){4}(?:[^,]*,){9}([\d.]+),", ass, re.M)}
    out = []
    for line in ass.splitlines():
        if not (m := _LINE.match(line)):
            continue
        a, b, style, body = m.groups()
        pos, size = re.search(r"\\pos\((\d+),(\d+)\)", body), re.search(r"\\fs(\d+)", body)
        if not pos or not size:
            continue
        font, pad = fonts.get(style, ("Arial", 8.0))
        rows = re.sub(r"\{[^}]*\}", "", body).split("\\N")
        w = max(text_width(r, font, int(size[1])) for r in rows) + 2 * pad
        h = len(rows) * int(size[1]) + 2 * pad
        out.append((_seconds(a), _seconds(b), (int(pos[1]) - w / 2, int(pos[2]) - h / 2, w, h)))
    return out


def _hits(a: Px, b: Px) -> bool:
    """Do two boxes overlap?"""
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def check_text(ass: str | None, layout: str, faces: list[Px]) -> list[str]:
    """What is wrong with the text: outside the safe area, over a face, or over other text."""
    problems = []
    boxes = text_boxes(ass) if ass else []
    if any(x < 0 or x + w > 1080 or y < SAFE_TOP or y + h > SAFE_BOTTOM for _, _, (x, y, w, h) in boxes):
        problems.append("text outside the safe area")
    if layout.startswith("FACECAM") and any(y < TOP_H for _, _, (_, y, _, _) in boxes):
        problems.append("text over the facecam")
    if any(_hits(box, f) for _, _, box in boxes for f in faces):
        problems.append("text over a face")
    for i, (a0, a1, p) in enumerate(boxes):
        if any(p != q and min(a1, b1) - max(a0, b0) > 0.02 and _hits(p, q) for b0, b1, q in boxes[i + 1:]):
            problems.append("two texts over each other")
            break
    return problems


def check_need(need: Px | None) -> list[str]:
    """`need`: where the part that must show lands in the clip, at the closest zoom."""
    if need and (need[0] < -12 or need[0] + need[2] > 1092):
        return ["something important is cropped off"]
    return []


def longest_still(frames: np.ndarray, fps: float) -> float:
    """The longest time the picture stands still, in seconds."""
    if len(frames) < 2:
        return 0.0
    change = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean(axis=(1, 2))
    best = run = 0
    for c in change:
        run = run + 1 if c < STILL else 0
        best = max(best, run)
    return best / fps


def check_file(clip: Path, source: Path, start: float, end: float, *, expected: float, layout: str,
               face: FaceResult, text_rows: list[tuple[float, float]] | None = None) -> list[str]:
    """What is wrong with the finished file itself."""
    problems = []
    info = ff.probe(clip)
    if (info["width"], info["height"]) != (1080, 1920) or abs(info["duration"] - expected) > 0.7:
        problems.append("wrong size or length")
    fps = 4.0
    out = ff.gray_frames(clip, fps=fps, size=(108, 192))
    src = ff.gray_frames(source, start=start, duration=end - start, fps=fps, size=(192, 108))
    keep = np.ones(192, dtype=bool)             # captions change even when the picture is frozen
    for top, bottom in text_rows or []:
        keep[max(0, int(top / 10)): int(bottom / 10) + 1] = False
    if len(out) < 2:
        problems.append("no picture")
    else:
        if longest_still(out[:, keep], fps) > longest_still(src, fps) + MAX_FROZEN_S:
            problems.append("the picture freezes")
        if float((out.mean(axis=(1, 2)) < 6).mean()) > float((src.mean(axis=(1, 2)) < 6).mean()) + 0.2:
            problems.append("the picture is black")
    heard, there = (ff.audio_loudness_per_second(clip),
                    ff.audio_loudness_per_second(source, start=start, duration=end - start))
    if len(there) and there.max() > SILENT_DB and (not len(heard) or heard.max() < SILENT_DB):
        problems.append("no sound")

    if face.kind in ("box", "fullcam") and layout != "GAMEPLAY_BLUR":
        faces = find_faces(sample_frames(clip, count=10))
        if layout == "FULLCAM":
            shown = [any(f[0] > 0 and f[0] + f[2] < 1 for f in main_faces(fr)) for fr in faces]
        else:
            seam = TOP_H / 1920
            shown = [any(f[1] + f[3] / 2 < seam and f[0] > -0.01 and f[0] + f[2] < 1.01 for f in fr) for fr in faces]
        # He also turns away in the source: half of what was found there is enough.
        if np.mean(shown or [False]) < 0.5 * _source_share(face):
            problems.append("the streamer's face is not in the frame")
    return problems


def _source_share(face: FaceResult) -> float:
    """In how many of the source's frames the streamer's face can be seen, from 0 to 1."""
    if not face.faces or not face.face:
        return 0.0
    if face.kind == "fullcam":
        return float(np.mean([bool(main_faces(fr)) for fr in face.faces]))
    x, y, w, h = face.box
    return float(np.mean([any(x <= f[0] + f[2] / 2 <= x + w and y <= f[1] + f[3] / 2 <= y + h for f in fr)
                          for fr in face.faces]))
