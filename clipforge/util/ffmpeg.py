"""Thin helpers around the ffmpeg and ffprobe command-line tools.

Why subprocess instead of a Python video library: ffmpeg does the decode,
filter and encode work natively (and on the GPU with NVENC), so Python only
has to build the command line.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .log import get_logger

log = get_logger("util.ffmpeg")


class FFmpegError(RuntimeError):
    """ffmpeg failed. The message holds its last lines."""

    pass


def tool(name: str) -> str:
    """Path of a command-line program. pip puts streamlink and yt-dlp next to
    this Python, which is not on PATH unless the environment is activated."""
    return shutil.which(name, path=str(Path(sys.executable).parent)) or shutil.which(name) or name


def have(name: str) -> bool:
    """Is this program installed?"""
    return shutil.which(tool(name)) is not None


def run(args: list[str], *, cwd: Path | None = None, timeout: float = 300) -> subprocess.CompletedProcess:
    """Run a command, raising FFmpegError with the tail of stderr on failure."""
    proc = subprocess.run(args, cwd=cwd, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-1200:]
        raise FFmpegError(f"{args[0]} exited {proc.returncode}: {tail}")
    return proc


def probe(path: Path) -> dict:
    """Return duration, size, fps and whether the file has audio."""
    out = run([
        "ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path),
    ], timeout=30).stdout
    data = json.loads(out)
    info = {"duration": float(data.get("format", {}).get("duration", 0) or 0), "has_audio": False,
            "width": 0, "height": 0, "fps": 30.0}
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video" and not info["width"]:
            info["width"] = int(stream.get("width", 0))
            info["height"] = int(stream.get("height", 0))
            num, _, den = (stream.get("avg_frame_rate") or "30/1").partition("/")
            try:
                info["fps"] = float(num) / float(den or 1) or 30.0
            except (ValueError, ZeroDivisionError):
                info["fps"] = 30.0
        elif stream.get("codec_type") == "audio":
            info["has_audio"] = True
    return info


@lru_cache(maxsize=1)
def nvenc_works() -> bool:
    """Try a tiny NVENC encode. Listing the encoder is not enough: ffmpeg lists
    h264_nvenc even on machines with no NVIDIA GPU."""
    if not have("ffmpeg"):
        return False
    try:
        run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "color=c=black:s=256x256:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-",
        ], timeout=20)
        return True
    except Exception:
        return False


def video_encoder_args(encoder: str, cq: int) -> list[str]:
    """Encoder flags. NVENC uses the GPU; libx264 is the CPU fallback."""
    if encoder == "auto":
        encoder = "h264_nvenc" if nvenc_works() else "libx264"
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(cq),
                "-b:v", "0", "-maxrate", "12M", "-bufsize", "24M", "-profile:v", "high",
                "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(cq), "-pix_fmt", "yuv420p"]


def audio_loudness_per_second(path: Path, *, start: float = 0, duration: float | None = None) -> np.ndarray:
    """Decode to 16kHz mono and return one loudness value (dB) per second.

    Each second takes the loudest 250ms window, so a short scream still shows.
    """
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", str(path)]
    if duration:
        args += ["-t", f"{duration:.3f}"]
    args += ["-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    try:
        raw = run(args, timeout=600).stdout
    except FFmpegError:
        return np.zeros(0)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    win = 4000
    n_win = len(samples) // win
    if n_win == 0:
        return np.zeros(0)
    rms = np.sqrt(np.mean(samples[: n_win * win].reshape(n_win, win) ** 2, axis=1) + 1e-10)
    db = 20 * np.log10(rms + 1e-6)
    n_sec = int(np.ceil(n_win / 4))
    padded = np.full(n_sec * 4, -120.0)
    padded[:n_win] = db
    return padded.reshape(n_sec, 4).max(axis=1)


def motion_per_second(path: Path, *, start: float = 0, duration: float | None = None,
                      mask_box: tuple[float, float, float, float] | None = None) -> np.ndarray:
    """Return one motion score per second from keyframes only.

    Why keyframes: decoding every frame of a 1080p60 stream costs about a CPU
    core per channel, which froze an 8-core machine with several streams open.
    `-skip_frame nokey` makes the decoder skip everything but keyframes (one
    every 1 to 2 seconds on Twitch), so this is roughly 50 times cheaper.
    Each keyframe is compared with the one before, and its score lands on the
    second its timestamp falls in. `mask_box` (x, y, w, h as fractions)
    blanks the facecam so a moving streamer does not count as gameplay.
    """
    w, h = 160, 90
    args = ["ffmpeg", "-hide_banner", "-loglevel", "info", "-skip_frame", "nokey"]
    if start:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", str(path)]
    if duration:
        args += ["-t", f"{duration:.3f}"]
    args += ["-an", "-vf", f"scale={w}:{h},format=gray,showinfo", "-fps_mode", "passthrough",
             "-f", "rawvideo", "-"]
    try:
        proc = run(args, timeout=120)
    except FFmpegError:
        return np.zeros(0)
    raw = proc.stdout
    n = len(raw) // (w * h)
    times = [float(t) for t in _PTS.findall(proc.stderr.decode("utf-8", "replace"))][:n]
    if n < 2:
        return np.zeros(max(n, 0))
    if len(times) < n:          # no timestamps: spread frames evenly
        span = duration or max(n - 1, 1)
        times = list(np.linspace(0, span, n, endpoint=False))
    t0 = times[0] if not start else 0.0
    frames = np.frombuffer(raw[: n * w * h], dtype=np.uint8).reshape(n, h, w).astype(np.float32)
    if mask_box:
        x, y, bw, bh = mask_box
        frames[:, int(y * h): int((y + bh) * h), int(x * w): int((x + bw) * w)] = 0
    diff = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    span = duration or (times[-1] - t0 + 1)
    n_sec = max(1, int(np.ceil(span)))
    out = np.zeros(n_sec)
    for i, d in enumerate(diff, start=1):
        sec = min(n_sec - 1, max(0, int(times[i] - t0)))
        out[sec] = max(out[sec], d)
    # Seconds between keyframes take the score of the next keyframe, so a
    # fast scene change reads as motion for the whole gap.
    last = 0.0
    for sec in range(n_sec - 1, -1, -1):
        if out[sec] == 0:
            out[sec] = last
        else:
            last = out[sec]
    return out


_PTS = re.compile(r"pts_time:\s*([0-9.]+)")


@lru_cache(maxsize=1)
def cuda_decode_works() -> bool:
    """Whether ffmpeg can decode H.264 on the NVIDIA GPU (-hwaccel cuda).
    Decoding a 1080p60 source on the CPU is the most expensive part of a
    render, so this frees the CPU for the live recorders."""
    if not have("ffmpeg"):
        return False
    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "probe.mp4"
        try:
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                 "testsrc=s=256x256:d=0.3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(sample)], timeout=20)
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(sample),
                 "-f", "null", "-"], timeout=20)
        except Exception:
            return False
    return True


def grab_frames(path: Path, times: list[float], out_dir: Path, *, width: int = 512) -> list[tuple[float, Path]]:
    """Save one small JPEG per timestamp, for the AI editor to look at.
    Each grab is a fast seek plus one decoded frame, so 8 frames cost well
    under a second."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, t in enumerate(times):
        out = out_dir / f"frame_{i:02d}.jpg"
        try:
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{max(0.0, t):.3f}",
                 "-i", str(path), "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "5", str(out)],
                timeout=30)
        except Exception as exc:
            log.debug("frame grab at %.1fs failed: %s", t, exc)
            continue
        if out.exists() and out.stat().st_size > 0:
            frames.append((t, out))
    return frames


def quiet_intervals(path: Path, *, start: float = 0, duration: float | None = None,
                    step: float = 0.05, below_median_db: float = 10, min_len: float = 0.3) -> list[tuple[float, float]]:
    """Stretches of near-silence, in seconds relative to `start`.

    Quiet means 50ms RMS more than `below_median_db` under the clip's median,
    so a loud stream and a quiet one are judged against themselves."""
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", str(path)]
    if duration:
        args += ["-t", f"{duration:.3f}"]
    args += ["-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    try:
        raw = run(args, timeout=120).stdout
    except FFmpegError:
        return []
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return quiet_from_samples(samples, 16000, step=step, below_median_db=below_median_db, min_len=min_len)


def sound_dips(path: Path, *, start: float, duration: float, below_db: float = 10) -> list[tuple[float, float]]:
    """Short dips in the sound, in seconds relative to `start`: where a cut is not heard."""
    try:
        raw = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(path), "-t", f"{duration:.3f}",
                   "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=120).stdout
    except FFmpegError:
        return []
    return dips_from_samples(np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, 16000, below_db=below_db)


def dips_from_samples(samples: np.ndarray, rate: int, *, below_db: float = 10, around_s: float = 1.0,
                      step: float = 0.02) -> list[tuple[float, float]]:
    """Stretches at least `below_db` under the sound of the second on either side.
    Measured against what is next to it, so music or a scream elsewhere in the
    clip does not matter."""
    win = int(rate * step)
    n = len(samples) // win if win else 0
    if n == 0:
        return []
    power = np.mean(samples[: n * win].reshape(n, win).astype(np.float64) ** 2, axis=1) + 1e-10
    reach = int(around_s / step)
    total = np.concatenate([[0.0], np.cumsum(power)])
    lo, hi = np.maximum(np.arange(n) - reach, 0), np.minimum(np.arange(n) + reach + 1, n)
    low = 10 * np.log10(power) <= 10 * np.log10((total[hi] - total[lo]) / (hi - lo)) - below_db
    edges = np.flatnonzero(np.diff(np.concatenate([[False], low, [False]]).astype(int)))
    return [(float(a * step), float(b * step)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 2]


def quiet_from_samples(samples: np.ndarray, rate: int, *, step: float = 0.05, below_median_db: float = 10,
                       min_len: float = 0.3) -> list[tuple[float, float]]:
    """The quiet stretches in a piece of sound, compared with how loud it usually is."""
    win = int(rate * step)
    n = len(samples) // win if win else 0
    if n == 0:
        return []
    rms = np.sqrt(np.mean(samples[: n * win].reshape(n, win) ** 2, axis=1) + 1e-10)
    db = 20 * np.log10(rms + 1e-6)
    quiet = db < (np.median(db) - below_median_db)
    spans, run_start = [], None
    for i, q in enumerate(list(quiet) + [False]):
        if q and run_start is None:
            run_start = i
        elif not q and run_start is not None:
            a, b = run_start * step, i * step
            if b - a >= min_len:
                spans.append((round(a, 3), round(b, 3)))
            run_start = None
    return spans


def cut(src: Path, out: Path, start: float, duration: float) -> Path:
    """Cut a piece out of a file without re-encoding (fast, keyframe-aligned)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{max(0, start):.3f}",
         "-i", str(src), "-t", f"{duration:.3f}", "-c", "copy", "-avoid_negative_ts", "make_zero",
         str(out)], timeout=120)
    return out


def gray_frames(path: Path, *, start: float = 0, duration: float | None = None, fps: float = 1.0,
                size: tuple[int, int] = (160, 90)) -> np.ndarray:
    """Small grayscale frames as an array (n, height, width), for quality checks."""
    w, h = size
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", str(path)]
    if duration:
        args += ["-t", f"{duration:.3f}"]
    args += ["-an", "-vf", f"fps={fps},scale={w}:{h},format=gray", "-f", "rawvideo", "-"]
    try:
        raw = run(args, timeout=120).stdout
    except FFmpegError:
        return np.zeros((0, h, w), dtype=np.uint8)
    n = len(raw) // (w * h)
    return np.frombuffer(raw[: n * w * h], dtype=np.uint8).reshape(n, h, w)
