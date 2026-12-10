"""Renders the final vertical clip with one ffmpeg command.

Four layouts:
- FACECAM_SPLIT: facecam on top, the middle of the gameplay below (the classic streamer-clip look).
- FACECAM_FIT: facecam on top, the WHOLE screen fitted below over a blurred
  copy. For screen shares, browsers and videos, where a center crop would cut
  off what the streamer is showing.
- GAMEPLAY_BLUR: the full frame in the middle over a blurred copy (no facecam).
- FULLCAM: a face-centered vertical crop (IRL or fullscreen camera).

Before any layout, empty bars around the picture (see framing.py) are
cropped away, so only the real picture is scaled up.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

from ..config import RenderCfg
from ..util import ffmpeg as ff
from ..util.log import get_logger
from .edit import Piece, output_duration, single_piece
from .facecam import FaceResult
from .framing import FULL, Box, remap_face

log = get_logger("render")

LAYOUTS = ["FACECAM_SPLIT", "FACECAM_FIT", "GAMEPLAY_BLUR", "FULLCAM"]
TOP_H = 640      # facecam region height in FACECAM_SPLIT
BOTTOM_H = 1280  # gameplay region height


def choose_layout(face: FaceResult, full_view: bool = False) -> str:
    """`full_view`: something important spans the screen (a screen share, a
    browser), so nothing may be cropped off the sides."""
    if full_view:
        return "FACECAM_FIT" if face.kind == "box" else "GAMEPLAY_BLUR"
    return {"box": "FACECAM_SPLIT", "fullcam": "FULLCAM"}.get(face.kind, "GAMEPLAY_BLUR")


def _even(value: float) -> int:
    return max(2, int(value) // 2 * 2)


def _blur_fill(src: str, out: str, w: int, h: int, t: str) -> str:
    """[src] fitted inside w x h, whole and uncropped, over a blurred copy."""
    return (f"[{src}]split=2[bs{out}{t}][fs{out}{t}];"
            f"[bs{out}{t}]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
            f"boxblur=24:4,eq=brightness=-0.08[bb{out}{t}];"
            f"[fs{out}{t}]scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=bicubic"
            f"[ff{out}{t}];"
            f"[bb{out}{t}][ff{out}{t}]overlay=(W-w)/2:(H-h)/2,setsar=1[{out}]")


def _facecam_crop(face_box: Box, src_w: int, src_h: int, out_w: int) -> tuple[int, int, int, int]:
    fx, fy, fw, fh = face_box
    # Facecam crop, widened or heightened to the top region's aspect ratio.
    target = out_w / TOP_H
    cw, ch = fw * src_w, fh * src_h
    if cw / ch < target:
        cw = min(src_w, ch * target)
    else:
        ch = min(src_h, cw / target)
    cx = min(max(fx * src_w + fw * src_w / 2 - cw / 2, 0), src_w - cw)
    cy = min(max(fy * src_h + fh * src_h / 2 - ch / 2, 0), src_h - ch)
    return _even(cw), _even(ch), int(cx), int(cy)


def layout_chain(layout: str, src_w: int, src_h: int, face: FaceResult, *, src: str = "0:v",
                 out: str = "v0", tag: str = "", out_w: int = 1080, out_h: int = 1920,
                 content: Box | None = None) -> str:
    """The filters that turn one 16:9 input into 9:16, from [src] to [out].
    `tag` keeps internal labels unique when the graph uses two inputs.
    `content` is the part of the frame with picture in it; the empty bars
    around it are cropped off the screen part. The facecam is always cut from
    the full frame, so a cam sitting in a black bar is never lost."""
    t = tag
    cam = face.box is not None and layout in ("FACECAM_SPLIT", "FACECAM_FIT")
    if not content or content == FULL:
        if cam:
            pre = f"[{src}]split=2[cam{t}][scr{t}];"
            return pre + _layout(layout, f"scr{t}", src_w, src_h, face, out=out, t=t, out_w=out_w,
                                 out_h=out_h, cam=(f"cam{t}", src_w, src_h))
        return _layout(layout, src, src_w, src_h, face, out=out, t=t, out_w=out_w, out_h=out_h)

    x, y, w, h = content
    ox, oy = int(x * src_w) // 2 * 2, int(y * src_h) // 2 * 2
    cw, ch = min(_even(w * src_w), src_w - ox), min(_even(h * src_h), src_h - oy)
    crop = f"crop={cw}:{ch}:{ox}:{oy}"
    if cam:
        pre = f"[{src}]split=2[cam{t}][raw{t}];[raw{t}]{crop}[scr{t}];"
        return pre + _layout(layout, f"scr{t}", cw, ch, face, out=out, t=t, out_w=out_w, out_h=out_h,
                             cam=(f"cam{t}", src_w, src_h))
    face = FaceResult(face.kind, remap_face(face.box, content), min(max((face.face_cx - x) / w, 0.0), 1.0))
    return f"[{src}]{crop}[scr{t}];" + _layout(layout, f"scr{t}", cw, ch, face, out=out, t=t,
                                                out_w=out_w, out_h=out_h)


def _layout(layout: str, src: str, src_w: int, src_h: int, face: FaceResult, *, out: str, t: str,
            out_w: int, out_h: int, cam: tuple[str, int, int] | None = None) -> str:
    """`src` is the screen picture; `cam` is (label, width, height) of the
    full frame the facecam is cut from."""
    if cam and layout in ("FACECAM_FIT", "FACECAM_SPLIT"):
        cam_src, full_w, full_h = cam
        fw, fh, fx, fy = _facecam_crop(face.box, full_w, full_h, out_w)
        top = f"[{cam_src}]crop={fw}:{fh}:{fx}:{fy},scale={out_w}:{TOP_H}:flags=bicubic,setsar=1[top{t}];"
        if layout == "FACECAM_FIT":
            bottom = _blur_fill(src, f"bot{t}", out_w, out_h - TOP_H, t) + ";"
        else:
            # Gameplay crop: a tall slice from the middle of the screen, where
            # the action usually is.
            gw = min(src_w, src_h * out_w / BOTTOM_H)
            gx = (src_w - gw) / 2
            bottom = (f"[{src}]crop={_even(gw)}:{_even(src_h)}:{int(gx) // 2 * 2}:0,"
                      f"scale={out_w}:{BOTTOM_H}:flags=bicubic,setsar=1[bot{t}];")
        return top + bottom + f"[top{t}][bot{t}]vstack=inputs=2[{out}]"
    if layout == "FULLCAM":
        cw = min(src_w, src_h * out_w / out_h)
        cx = min(max(face.face_cx * src_w - cw / 2, 0), src_w - cw)
        return f"[{src}]crop={_even(cw)}:{_even(src_h)}:{int(cx)}:0,scale={out_w}:{out_h}:flags=bicubic,setsar=1[{out}]"
    return _blur_fill(src, out, out_w, out_h, t)


def video_filter(layout: str, src_w: int, src_h: int, face: FaceResult, ass_name: str | None,
                 out_w: int = 1080, out_h: int = 1920, content: Box | None = None) -> str:
    """The -filter_complex string for a single uncut piece."""
    chain = layout_chain(layout, src_w, src_h, face, out_w=out_w, out_h=out_h, content=content)
    if ass_name:
        # A bare file name: ffmpeg runs with the clip's folder as its working
        # directory, which avoids escaping Windows drive-letter colons.
        return chain + f";[v0]subtitles={ass_name}[v]"
    return chain + ";[v0]null[v]"


def _zoom(z: float, out_w: int, out_h: int) -> str:
    if z <= 1.001:
        return ""
    return f",scale=trunc(iw*{z:.3f}/2)*2:trunc(ih*{z:.3f}/2)*2,crop={out_w}:{out_h},setsar=1"


def edit_graph(pieces: list[Piece], layout: str, src_w: int, src_h: int, face: FaceResult,
               ass_name: str | None, *, has_audio: bool, offsets: dict[str, float], lufs: float,
               out_w: int = 1080, out_h: int = 1920, content: Box | None = None) -> str:
    """One filter graph that plays the pieces in order and adds captions.

    Main pieces come from input 0 and the cold open from input 1. The layout
    runs once per input; then `split` hands each piece its slice. Main pieces
    are in time order, so split never has to hold many frames; the cold open
    jumps ahead in time, which is why it reads its own copy of the file.
    `offsets` is where each input starts in snapshot seconds.
    """
    graph: list[str] = []
    labels: list[str] = []
    for src_name, idx in (("cold", 1), ("main", 0)):
        group = [p for p in pieces if p.source == src_name]
        if not group:
            continue
        tag = "c" if src_name == "cold" else "m"
        off = offsets[src_name]
        graph.append(layout_chain(layout, src_w, src_h, face, src=f"{idx}:v", out=f"L{tag}", tag=tag,
                                  out_w=out_w, out_h=out_h, content=content))
        n = len(group)
        vnames = [f"s{tag}{i}" for i in range(n)]
        anames = [f"r{tag}{i}" for i in range(n)]
        graph.append(f"[L{tag}]split={n}" + "".join(f"[{v}]" for v in vnames) if n > 1
                     else f"[L{tag}]null[{vnames[0]}]")
        if has_audio:
            graph.append(f"[{idx}:a]asplit={n}" + "".join(f"[{a}]" for a in anames) if n > 1
                         else f"[{idx}:a]anull[{anames[0]}]")
        for i, p in enumerate(group):
            a, b = max(0.0, p.src_a - off), max(0.0, p.src_b - off)
            graph.append(f"[{vnames[i]}]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS"
                         f"{_zoom(p.zoom, out_w, out_h)}[pv{tag}{i}]")
            if has_audio:
                fade = min(0.01, (b - a) / 4)
                graph.append(f"[{anames[i]}]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS,"
                             f"afade=t=in:d={fade:.3f},afade=t=out:st={max(0.0, b - a - fade):.3f}:d={fade:.3f}"
                             f"[pa{tag}{i}]")
            labels.append(f"[pv{tag}{i}]" + (f"[pa{tag}{i}]" if has_audio else ""))
    n = len(labels)
    graph.append("".join(labels) + f"concat=n={n}:v=1:a={1 if has_audio else 0}" +
                 ("[vc][ac]" if has_audio else "[vc]"))
    graph.append(f"[vc]subtitles={ass_name}[v]" if ass_name else "[vc]null[v]")
    if has_audio:
        graph.append(f"[ac]loudnorm=I={lufs}:TP=-1.5:LRA=11[a]")
    return ";".join(graph)


@dataclass
class RenderResult:
    path: Path
    preview_path: Path
    layout: str
    seconds: float
    encoder: str
    duration: float = 0.0


def render_clip(snapshot: Path, start: float, end: float, *, layout: str, face: FaceResult,
                ass_text: str | None, out_path: Path, cfg: RenderCfg,
                plan: list[Piece] | None = None, info: dict | None = None,
                content: Box | None = None) -> RenderResult:
    """Render the clip. `plan` is the edit (jump cuts, cold open, zoom); with
    no plan, [start, end] plays straight through. Blocking: call it from a
    worker thread.

    Tries, in order: GPU decode with a fast seek, CPU decode with a fast
    seek, then an exact (slow) seek that decodes from the top of the file.
    GPU decoding matters because decoding 1080p60 on the CPU competes with
    the live recorders.
    """
    t0 = time.time()
    info = info or ff.probe(snapshot)
    work = out_path.parent
    work.mkdir(parents=True, exist_ok=True)
    if layout in ("FACECAM_SPLIT", "FACECAM_FIT") and not face.box:
        layout = "GAMEPLAY_BLUR"
    pieces = plan or single_piece(start, end)

    ass_name = None
    if ass_text:
        ass_name = out_path.stem + ".ass"
        (work / ass_name).write_text(ass_text, encoding="utf-8")

    fps = min(info["fps"] or 30.0, float(cfg.max_fps))
    encoder = cfg.encoder
    if encoder == "auto":
        encoder = "h264_nvenc" if ff.nvenc_works() else "libx264"

    # Render to a temporary name and swap it in when finished, so nothing
    # ever reads a half-written clip.
    tmp = out_path.with_name(out_path.stem + ".rendering.mp4")
    src = str(snapshot.resolve())
    main = [p for p in pieces if p.source == "main"]
    cold = [p for p in pieces if p.source == "cold"]

    def command(fast_seek: bool, gpu: bool) -> list[str]:
        # Recorded live video can contain damaged frames. Tolerate them
        # instead of failing the whole clip.
        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-max_error_rate", "1.0"]
        offsets = {}
        for name, group in (("main", main), ("cold", cold)):
            if not group:
                continue
            a = min(p.src_a for p in group) if fast_seek else 0.0
            b = max(p.src_b for p in group)
            offsets[name] = a
            if gpu:
                args += ["-hwaccel", "cuda"]
            args += ["-fflags", "+genpts+discardcorrupt"]
            if a > 0:
                args += ["-ss", f"{a:.3f}"]
            args += ["-t", f"{b - a + 0.5:.3f}", "-i", src]
        if not main:          # the graph always reads input 0 as the main input
            raise ValueError("an edit needs at least one main piece")
        if not cold:
            offsets.setdefault("cold", 0.0)
        graph = edit_graph(pieces, layout, info["width"], info["height"], face, ass_name,
                           has_audio=info["has_audio"], offsets=offsets, lufs=cfg.loudness_lufs,
                           out_w=cfg.width, out_h=cfg.height, content=content)
        args += ["-filter_complex", graph, "-map", "[v]"]
        if info["has_audio"]:
            args += ["-map", "[a]", "-c:a", "aac", "-b:a", "160k", "-ar", "48000"]
        return args + ["-r", f"{fps:.3f}", *ff.video_encoder_args(encoder, cfg.cq),
                       "-movflags", "+faststart", tmp.name]

    attempts = [(True, True)] if ff.cuda_decode_works() else []
    attempts += [(True, False), (False, False)]
    expected = output_duration(pieces)
    last_error: Exception | None = None
    for fast_seek, gpu in attempts:
        try:
            ff.run(command(fast_seek, gpu), cwd=work, timeout=240)
            got = ff.probe(tmp)
            # A fast seek can land past the last keyframe of a damaged buffer:
            # ffmpeg then writes the audio and no picture, without an error.
            if not got["width"]:
                raise ff.FFmpegError("render has no video (the seek missed a keyframe)")
            if got["duration"] < min(1.0, expected * 0.5):
                raise ff.FFmpegError(f"render produced {got['duration']:.1f}s, expected {expected:.1f}s")
            break
        except ff.FFmpegError as exc:
            last_error = exc
            log.warning("render attempt (fast_seek=%s, gpu=%s) failed: %s", fast_seek, gpu, str(exc)[-300:])
    else:
        raise last_error or ff.FFmpegError("render failed")
    replace_file(tmp, out_path)

    preview = out_path.with_name(out_path.stem + "_preview.mp4")
    make_preview(out_path, preview, cfg)
    return RenderResult(out_path, preview, layout, time.time() - t0, encoder, expected)


def replace_file(src: Path, dst: Path) -> None:
    """Move `src` over `dst`. On Windows this fails while another program has
    `dst` open (for example Discord uploading it), so retry briefly."""
    for attempt in range(10):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(0.5)
    os.replace(src, dst)


def make_preview(src: Path, out: Path, cfg: RenderCfg) -> Path:
    """A small copy for Discord, kept under the upload limit by capping bitrate."""
    duration = max(ff.probe(src)["duration"], 1.0)
    total_kbps = int(cfg.preview_max_mb * 8000 * 0.9 / duration)
    video_kbps = max(300, min(3000, total_kbps - 96))
    # Sized by width: the clip is vertical, so "480 high" was only 270 wide.
    # 30 fps keeps each frame sharper at Discord's file-size limit.
    tmp = out.with_name(out.stem + ".rendering.mp4")
    ff.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
            "-vf", f"scale={cfg.preview_width}:-2,fps=30", "-c:v", "libx264", "-preset", "fast",
            "-b:v", f"{video_kbps}k", "-maxrate", f"{video_kbps}k", "-bufsize", f"{video_kbps * 2}k",
            "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(tmp)], timeout=180)
    replace_file(tmp, out)
    return out
