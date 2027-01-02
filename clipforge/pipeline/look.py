"""Asks the AI what must stay visible when a clip is cropped to a phone.

One small call per clip that passed, apart from the judge so that framing can
never change which clips are picked. Without an answer the framing falls back
to the picture itself (see render/framing.py).
"""
from __future__ import annotations

import asyncio
import base64
import shutil
from pathlib import Path
from types import SimpleNamespace

from ..config import Config
from ..db import Database
from ..util import ffmpeg as ff
from ..util.log import get_logger
from . import rank as ai

log = get_logger("pipeline.look")
COLUMNS = 20
CAMERAS = ("small", "full", "none", "mixed")


def times(start: float, end: float, payoff: float | None) -> list[float]:
    """Six stills: spread over the cut, with two at the payoff."""
    span = end - start
    spread = [start + span * f for f in (0.08, 0.35, 0.62, 0.92)]
    close = [payoff, payoff + 0.7] if payoff is not None else [start + span * 0.5, start + span * 0.78]
    return sorted(round(min(max(t, start), max(start, end - 0.2)), 2) for t in spread + close)


def add_ruler(path: Path) -> None:
    """Numbers the columns on top of a still: models read a label far
    better than they guess a position."""
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(path) as im:
        im = im.convert("RGB")
    band = max(14, im.width // 24)
    out = Image.new("RGB", (im.width, im.height + band), "white")
    out.paste(im, (0, band))
    draw, font = ImageDraw.Draw(out), ImageFont.load_default(size=max(9, int(im.width / COLUMNS * 0.62)))
    for i in range(COLUMNS):
        x = im.width * i / COLUMNS
        draw.line([(x, 0), (x, out.height if i else band)], fill=(255, 255, 255), width=1)
        draw.line([(x, 0), (x, band)], fill="black", width=2)
        draw.text((x + im.width / COLUMNS / 2, band / 2), str(i), fill="black", font=font, anchor="mm")
    out.save(path, "JPEG", quality=85)


def parse(raw: dict) -> dict | None:
    """The answer with only usable values, or None. `need` is left and right as
    fractions of the frame's width."""
    if raw.get("camera") not in CAMERAS:
        return None
    note = {"camera": raw["camera"], "matters": str(raw.get("matters") or "")[:120], "need": None,
            "visual": raw.get("visual") is True, "spoils": raw.get("spoils") is not False,
            "alone": raw.get("alone") is True}
    try:
        left, right = int(raw["left"]), int(raw["right"])
    except (KeyError, TypeError, ValueError):
        return note
    if 0 <= left <= right < COLUMNS:
        note["need"] = [left / COLUMNS, (right + 1) / COLUMNS]
    return note


async def look(cfg: Config, db: Database | None, *, video: Path, start: float, end: float, payoff: float | None,
               what_happens: str, said: str, work: Path, cache_dir: Path | None = None,
               usage: dict | None = None) -> dict | None:
    """What must stay visible, or None. Never raises."""
    if not cfg.env.get("DEEPSEEK_API_KEY"):
        return None
    folder = work / "look"
    try:
        frames = await asyncio.to_thread(ff.grab_frames, video, times(start, end, payoff), folder, width=480)
        for _, path in frames:
            add_ruler(path)
        picture = base64.b64encode(ai.contact_sheet(frames, width=480)[0]).decode("ascii")
        ctx = SimpleNamespace(cache_dir=cache_dir, usage=usage if usage is not None else
                              {"input": 0, "output": 0, "cost": 0.0, "cached": 0, "calls": 0})
        at = f"{payoff - start:.1f}s into the clip" if payoff is not None else "unknown"
        reply = await ai._complete(ctx, cfg, db, dict(
            model=await ai.resolve_model(cfg), temperature=0, max_tokens=150, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": ai._template("look_system.txt")},
                      {"role": "user", "content": [
                          {"type": "text", "text": f"What happens: {what_happens or '(unknown)'}\nPayoff: {at}\n"
                                                   f"Stills at: {', '.join(f'{t - start:.1f}s' for t, _ in frames)}\n"
                                                   f"Said: {said[:1200] or '(nothing)'}"},
                          {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{picture}"}}]}],
            extra_body={"thinking": {"type": "disabled"}}), 40.0)
        return parse(ai._json_object(reply))
    except Exception as exc:
        log.warning("no framing note from the AI, using the picture alone: %s", exc)
        return None
    finally:
        shutil.rmtree(folder, ignore_errors=True)
