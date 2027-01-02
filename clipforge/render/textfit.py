"""Measures on-screen text with the real font file, then wraps and shrinks it
to fit. libass does not report sizes, so this has to happen before rendering."""
from __future__ import annotations

import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from ..util.log import get_logger

log = get_logger("render.textfit")

MAX_WIDTH = 800      # keeps text clear of the app buttons on the right
MIN_SIZE = 10
_UNITS = 1000        # measure once at this em size, then scale


@lru_cache(maxsize=16)
def font_file(name: str) -> Path | None:
    """The file libass draws an installed font name with, or None. Every style is
    bold, so that is the font's bold file when it has one, which is wider."""
    if sys.platform == "win32":
        import os
        import winreg
        wanted = (f"{name} bold".lower(), name.lower())
        found: dict[str, Path] = {}
        for root, folder in ((winreg.HKEY_LOCAL_MACHINE, Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"),
                             (winreg.HKEY_CURRENT_USER, Path())):
            try:
                with winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts") as key:
                    for i in range(winreg.QueryInfoKey(key)[1]):
                        label, value, _ = winreg.EnumValue(key, i)
                        label = label.rsplit(" (", 1)[0].lower()
                        if label in wanted:
                            found.setdefault(label, folder / value)
            except OSError:
                continue
        return next((found[w] for w in wanted if w in found), None)
    elif shutil.which("fc-match"):
        out = subprocess.run(["fc-match", "-f", "%{file}", f"{name}:bold"], capture_output=True, text=True, timeout=20)
        if out.returncode == 0 and out.stdout:
            return Path(out.stdout)
    return None


@lru_cache(maxsize=16)
def _font(name: str):
    """(font, line height at _UNITS), or None when the file cannot be read."""
    path = font_file(name)
    try:
        font = ImageFont.truetype(str(path), _UNITS) if path else None
    except OSError:
        font = None
    if font is None:
        log.warning("font %r not found; text sizes are estimated", name)
        return None
    return font, sum(font.getmetrics())


@lru_cache(maxsize=4096)
def text_width(text: str, font_name: str, size: float) -> float:
    """Width in pixels at an ASS font size. ASS sizes are the full line height
    (ascent + descent), not the em size, so scale by the font's own ratio."""
    loaded = _font(font_name)
    if loaded is None:
        return len(text) * size * 0.75      # wider than nearly any real font
    font, line = loaded
    return font.getlength(text) * size / line


def fit(tokens: list[str], font_name: str, size: int, pad: int) -> tuple[int, int | None]:
    """(font size, index of the token that starts line two, or None).

    One line if it fits, else the most even split into two, else shrink.
    `pad` is the outline or box added on each side."""
    limit = MAX_WIDTH - 2 * pad
    while True:
        def width(part: list[str]) -> float:
            return text_width(" ".join(part), font_name, size)
        if width(tokens) <= limit:
            return size, None
        if len(tokens) > 1:
            widest, split = min((max(width(tokens[:i]), width(tokens[i:])), i) for i in range(1, len(tokens)))
            if widest <= limit:
                return size, split
        if size <= MIN_SIZE:
            return size, None
        size -= 1
