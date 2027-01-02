"""Turns a chosen cut into a finished vertical clip: framing, edit, text,
render, then a check of the result. Live clips, re-renders and the framing test
set all go through here, so what is tested is what is sent.

A clip that fails its check is rendered once more showing the whole screen,
which cannot crop anything off. What is still wrong then goes to the owner as a
note on the clip, and stops it from posting by itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..config import Config
from ..pipeline.transcribe import Word
from ..util import ffmpeg as ff
from ..util.log import get_logger
from .captions import CAP_HALF, CARD_ROOM, build_ass, place_text
from .check import check_file, check_need, check_text
from .edit import COLD_ZOOM, ZOOM, Piece, add_beats, map_words, output_duration, pick_style
from .facecam import FaceResult, detect_facecam, main_faces, steady_faces
from .framing import FULL, Framing, plan_framing
from .render import RenderResult, face_in_output, output_box, render_clip

log = get_logger("render.compose")
Px = tuple[float, float, float, float]
ZOOMS = (ZOOM, COLD_ZOOM, 1.08, 1.06, 1.04)
HAIR = 0.35                 # hair or a hat above a face, as a share of its height
UNSURE_ZOOM = 1.06          # nobody said what matters: never closer than this on a whole screen


@dataclass
class Composed:
    """A finished clip, how it was made, and what the check found."""

    rendered: RenderResult | None           # None only inside this file, for a crop that cannot work
    framing: Framing
    plan: list[Piece]
    problems: list[str] = field(default_factory=list)       # still wrong after the retry
    first_try: list[str] = field(default_factory=list)      # what made it fall back to the whole screen
    ass: str = ""


def safe_zoom(keep: tuple[float, float]) -> tuple[float, float]:
    """(closest zoom, point that stays still) so that `keep` (left and right, as
    fractions of the clip's width) stays inside the frame."""
    a, b = keep
    for z in ZOOMS:
        lo, hi = max(0.0, (b * z - 1) / (z - 1)), min(1.0, a * z / (z - 1))
        if lo <= hi:
            return z, min(max((a + b) / 2, lo), hi)
    return 1.0, 0.5


def screen_faces(face: FaceResult, w: int, h: int, f: Framing) -> list[Px]:
    """Faces the text must not cover, in output pixels: the streamer's and those
    of people on the screen."""
    out = []
    if mine := face_in_output(f.layout, w, h, face, f.content, f.crop_x):
        out.append(mine)
    if f.layout == "FULLCAM" and face.faces:
        # He moves: keep clear of where his face usually is, not only its middle place.
        seen = [max(m, key=lambda q: q[3]) for fr in face.faces if (m := main_faces(fr))]
        if seen:
            top, bottom = np.percentile([q[1] - HAIR * q[3] for q in seen], 15), np.percentile([q[1] + q[3] for q in seen], 85)
            x0, x1 = min(q[0] for q in seen), max(q[0] + q[2] for q in seen)
            out.append(output_box((x0, top, x1 - x0, bottom - top), f.layout, w, h, face, f.content, f.crop_x))
        return out
    for other in steady_faces(face.faces, share=0.4) if face.faces else []:
        inside = face.box and (face.box[0] <= other[0] + other[2] / 2 <= face.box[0] + face.box[2]
                               and face.box[1] <= other[1] + other[3] / 2 <= face.box[1] + face.box[3])
        if other[3] < 0.1 or (inside and f.layout != "GAMEPLAY_BLUR"):
            continue
        out.append(output_box(other, f.layout, w, h, face, f.content, f.crop_x))
    return [q for q in out if q[0] < 1080 and q[0] + q[2] > 0]


def compose(snapshot: Path, start: float, end: float, words: list[Word], plan: list[Piece], cfg: Config, *,
            out_path: Path, hook: str = "", context: str = "", note: dict | None = None, editor: str = "",
            seed: str = "", layout: str | None = None, info: dict | None = None,
            face: FaceResult | None = None, beats: bool = True) -> Composed:
    """Blocking: call it from a worker thread. `layout` is the owner's own
    choice and is kept even when the check does not like it."""
    info = info or ff.probe(snapshot)
    face = face or detect_facecam(snapshot, start, end)
    frames = ff.gray_frames(snapshot, start=start, duration=end - start, fps=2.0, size=(320, 180))
    framing = plan_framing(frames, face, note=note, editor=editor)
    if layout and layout != framing.layout:
        if layout.startswith("FACECAM") and not face.box:
            layout = "GAMEPLAY_BLUR"
        middle = None
        if framing.need and layout in ("FACECAM_SPLIT", "FULLCAM"):
            x, _, w, _ = framing.content
            middle = min(1.0, max(0.0, (sum(framing.need) / 2 - x) / w))
        framing = replace(framing, layout=layout, crop_x=middle, by="owner", why="layout chosen by hand")
    done = _once(snapshot, start, end, words, plan, cfg, out_path, hook, context, seed, info, face, framing, beats)
    if not done.problems or framing.by == "owner":
        return done
    log.warning("clip check: %s (%s)", ", ".join(done.problems), framing.layout)
    first = done.problems
    if not framing.full:
        safe = replace(framing, layout="FACECAM_FIT" if face.box else "GAMEPLAY_BLUR", crop_x=None, by="safe",
                       why="the crop failed its check: " + ", ".join(first))
        done = _once(snapshot, start, end, words, plan, cfg, out_path, hook, context, seed, info, face, safe, beats)
        if done.problems:
            log.warning("clip check, whole screen: %s", ", ".join(done.problems))
    done.first_try = first
    return done


def _once(snapshot: Path, start: float, end: float, words: list[Word], plan: list[Piece], cfg: Config,
          out_path: Path, hook: str, context: str, seed: str, info: dict, face: FaceResult, framing: Framing,
          beats: bool) -> Composed:
    """One try: place the text, render, and check the result."""
    s, w, h = cfg.settings, info["width"], info["height"]
    layout, content = framing.layout, framing.content or FULL
    faces = screen_faces(face, w, h, framing)

    # How close the edit may zoom without pushing a face or what matters off the sides.
    must = [(q[0], q[0] + q[2]) for q in faces if q[0] > 0 and q[0] + q[2] < 1080]
    need = None
    if framing.need:
        need = output_box((framing.need[0], 0.0, framing.need[1] - framing.need[0], 1.0), layout, w, h, face,
                          content, framing.crop_x)
        must.append((max(0.0, need[0]), min(1080.0, need[0] + need[2])))
    limit, still_x = safe_zoom((min(a for a, _ in must) / 1080, max(b for _, b in must) / 1080)) if must else (ZOOM, 0.5)
    if framing.full and not framing.need:
        limit = min(limit, UNSURE_ZOOM)
    still = (still_x, 640 / 1920 if layout.startswith("FACECAM") else 0.45)       # the facecam's border stays put
    if beats:
        plan = add_beats(plan, words, max_still=s.edit.max_still_s, style=pick_style(seed or str(snapshot)),
                         max_zoom=limit)
    plan = [replace(p, zoom=min(p.zoom, limit)) for p in plan]

    place = place_text(layout, [(q[1], q[1] + q[3]) for q in faces])
    length = output_duration(plan)
    ass = build_ass(map_words(words, plan), clip_start=0.0, clip_end=length, layout=layout, hook_text=hook,
                    context_text=context, font=s.render.caption_font, highlight=s.render.caption_highlight,
                    censor=s.render.censor, glossary=cfg.glossary, place=place,
                    min_prob=s.render.min_word_prob)
    closest = max(p.zoom for p in plan)
    if need:
        x = still_x * 1080 + (need[0] - still_x * 1080) * closest
        need = (x, need[1], need[2] * closest, need[3])
    rows = [(place.caption_y - CAP_HALF, place.caption_y + CAP_HALF), (place.card_top, place.card_top + CARD_ROOM),
            (place.caption_y_under_card - CAP_HALF, place.caption_y_under_card + CAP_HALF)]
    problems = check_text(ass, layout, faces) + check_need(need)
    if problems and not framing.full and framing.by != "owner":
        return Composed(None, framing, plan, problems, ass=ass)       # known before rendering: go to the whole screen
    rendered = render_clip(snapshot, start, end, layout=layout, face=face, ass_text=ass, out_path=out_path,
                           cfg=s.render, plan=plan, info=info, content=content, crop_x=framing.crop_x, still=still)
    framing = replace(framing, layout=rendered.layout)

    if (s.render.width, s.render.height) == (1080, 1920):
        problems += check_file(rendered.path, snapshot, start, end, expected=length, layout=rendered.layout,
                               face=face, text_rows=rows)
    return Composed(rendered, framing, plan, problems, ass=ass)
