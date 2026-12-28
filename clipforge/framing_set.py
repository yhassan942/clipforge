"""The framing test set: a fixed list of real moments, rendered the same way as
live clips and checked automatically (`clipforge framing`).

The list is `data/testset/framing.json`. Speech and AI replies are cached, so a
second run is free. Nothing is saved to the clip list or sent anywhere.
"""
from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import Config
from .pipeline import look, process
from .pipeline.transcribe import Word
from .render.compose import compose
from .testset import home
from .util import ffmpeg as ff

SHEET_W = 270


def load(cfg: Config) -> list[dict]:
    return json.loads((home(cfg) / "framing.json").read_text(encoding="utf-8"))


def heard(cfg: Config, item: dict, video: Path) -> list[Word]:
    """The words of the footage, transcribed once."""
    path = home(cfg) / "cache" / "speech" / f"framing_{item['name']}.json"
    if not path.exists():
        found = process.transcribe(video)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([[w.w, w.start, w.end, w.prob] for w in found.words]), encoding="utf-8")
    return [Word(*w) for w in json.loads(path.read_text(encoding="utf-8"))]


def sheet(rows: list[dict], out: Path) -> Path:
    """Three stills from each clip in one picture, two clips per row."""
    from PIL import Image, ImageDraw, ImageFont

    height = SHEET_W * 16 // 9
    font = ImageFont.load_default(size=20)
    cell_w, cell_h = SHEET_W * 3 + 24, height + 40
    columns = 3
    page = Image.new("RGB", (cell_w * columns, cell_h * -(-len(rows) // columns)), "white")
    draw = ImageDraw.Draw(page)
    for i, r in enumerate(rows):
        x, y = i % columns * cell_w, i // columns * cell_h
        verdict = "OK" if not r["problems"] else "FAILED: " + ", ".join(r["problems"])
        draw.text((x + 6, y + 8), f"{i + 1}. {r['name']}  {r['layout']}  {verdict}", fill="black", font=font)
        folder = out.parent / "stills" / r["name"]
        length = ff.probe(Path(r["file"]))["duration"]
        shots = ff.grab_frames(Path(r["file"]), [min(1.2, length / 3), length * 0.5, length * 0.85], folder, width=SHEET_W)
        for k, (_, path) in enumerate(shots):
            with Image.open(path) as im:
                page.paste(im.convert("RGB").resize((SHEET_W, height)), (x + 6 + k * (SHEET_W + 6), y + 36))
    page.save(out, "JPEG", quality=88)
    return out


async def run(cfg: Config, db, only: list[str] | None = None) -> dict:
    items = [i for i in load(cfg) if not only or i["name"] in only]
    folder = cfg.path("stage4", "after")
    usage = {"input": 0, "output": 0, "cost": 0.0, "cached": 0, "calls": 0}
    words = {i["name"]: await asyncio.to_thread(heard, cfg, i, Path(i["video"])) for i in items}    # one at a time: the GPU

    async def prepare(i: dict) -> tuple:
        video, spoken = Path(i["video"]), words[i["name"]]
        said = " ".join(w.w for w in spoken if i["start"] - 0.1 <= w.start <= i["end"])
        note = await look.look(cfg, db, video=video, start=i["start"], end=i["end"], payoff=i["payoff"],
                               what_happens=i["what_happens"], said=said, work=folder / i["name"],
                               cache_dir=home(cfg) / "cache" / "llm", usage=usage)
        return i, video, spoken, note, await process.build_edit(video, i["start"], i["end"], spoken, i["payoff"], cfg, note)

    ready = await asyncio.gather(*map(prepare, items))

    def one(job) -> dict:
        i, video, words, note, plan = job
        made = compose(video, i["start"], i["end"], words, plan, cfg, out_path=folder / i["name"] / "clip.mp4",
                       hook=i.get("hook", ""), context=i.get("context", ""), note=note, seed=i["name"])
        return {"name": i["name"], "layout": made.rendered.layout, "why": made.framing.why, "by": made.framing.by,
                "note": note, "problems": made.problems, "first_try": made.first_try, "crop_x": made.framing.crop_x,
                "file": str(made.rendered.path), "zooms": [round(p.zoom, 2) for p in made.plan],
                "longest_still_s": round(max(p.length for p in made.plan), 1), "cold": made.plan[0].source == "cold"}

    with ThreadPoolExecutor(4) as pool:   # two GPU encoders and a little CPU work at once
        rows = list(await asyncio.gather(*(asyncio.get_running_loop().run_in_executor(pool, one, j) for j in ready)))
    page = sheet(rows, cfg.path("stage4", "") / "sheet.jpg")
    result = {"rows": rows, "usage": usage, "sheet": str(page)}
    (page.parent / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result
