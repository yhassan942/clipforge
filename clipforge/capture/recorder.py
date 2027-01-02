"""Records a live stream into a rolling buffer of short segments.

A clip can only be cut from footage already on disk. Keeping the last 15
minutes of every watched stream means any moment is ready to cut the instant
it is detected. Recording copies the stream as-is (no re-encode), so it costs
almost no CPU.
"""
from __future__ import annotations

import asyncio
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from ..util import ffmpeg as ff
from ..util.log import get_logger

log = get_logger("capture.recorder")


@dataclass
class Segment:
    """One recorded piece of a stream, and when it happened in real time."""

    path: Path
    wall_start: float
    wall_end: float


class RingBuffer:
    """The completed segments of one stream, oldest first, on a wall-clock timeline.

    Chat timestamps are wall-clock, so video needs the same clock. Each
    segment's end time is the moment it was seen to finish.
    """

    def __init__(self, max_segments: int):
        self.max_segments = max_segments
        self.segments: list[Segment] = []

    def add(self, segment: Segment) -> list[Segment]:
        """Add a segment and return the ones that fell off the end."""
        self.segments.append(segment)
        dropped = self.segments[:-self.max_segments]
        self.segments = self.segments[-self.max_segments:]
        return dropped

    def latest_end(self) -> float:
        """Up to what time there is footage."""
        return self.segments[-1].wall_end if self.segments else 0.0

    def between(self, t0: float, t1: float) -> list[Segment]:
        """The pieces that overlap a stretch of time."""
        return [s for s in self.segments if s.wall_end > t0 and s.wall_start < t1]


class Recorder:
    """Runs `streamlink | ffmpeg` and tracks finished segments."""

    def __init__(self, url: str, out_dir: Path, *, segment_seconds: int = 10, ring_segments: int = 90,
                 max_height: int = 1080):
        self.url = url
        self.out_dir = out_dir
        self.segment_seconds = segment_seconds
        self.ring = RingBuffer(ring_segments)
        self.max_height = max_height
        self._streamlink: subprocess.Popen | None = None
        self._ffmpeg: subprocess.Popen | None = None
        self._seen: set[str] = set()
        self._last_new_segment = time.time()
        self._run = 0
        self._started_at = time.time()
        self.restarts = 0

    def _quality(self) -> str:
        """What to ask streamlink for, best first."""
        # Best quality at or under the cap, e.g. "1080p60,1080p,720p60,720p,best".
        heights = [h for h in (1080, 720, 480) if h <= self.max_height]
        return ",".join(f"{h}p60,{h}p" for h in heights) + ",best"

    def start(self) -> None:
        """Start recording: streamlink downloads, ffmpeg splits it into pieces."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._run += 1
        # A new file prefix per run so a restart never overwrites kept segments.
        pattern = str(self.out_dir / f"r{self._run}_%05d.ts")
        self._streamlink = subprocess.Popen(
            [ff.tool("streamlink"), "--stdout", "--retry-streams", "5", "--retry-open", "3",
             "--twitch-disable-ads", self.url, self._quality()],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._ffmpeg = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-c", "copy",
             "-f", "segment", "-segment_time", str(self.segment_seconds), "-reset_timestamps", "1",
             "-segment_format", "mpegts", pattern],
            stdin=self._streamlink.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Let streamlink receive SIGPIPE if ffmpeg exits.
        assert self._streamlink.stdout is not None
        self._streamlink.stdout.close()
        self._last_new_segment = time.time()
        self._started_at = time.time()
        log.info("recording %s -> %s", self.url, self.out_dir)

    def stop(self) -> None:
        """Stop both programs, by force if they do not listen."""
        for proc in (self._ffmpeg, self._streamlink):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self._ffmpeg = self._streamlink = None

    def alive(self) -> bool:
        """Is it still recording? False when ffmpeg has ended."""
        return bool(self._ffmpeg and self._ffmpeg.poll() is None)

    def poll_new_segments(self) -> list[Segment]:
        """Find segments that just finished. A segment is finished once the
        next file in the sequence exists. Call about once a second."""
        files = sorted(self.out_dir.glob(f"r{self._run}_*.ts"))
        new: list[tuple[Path, float]] = []
        for path in files[:-1]:
            if path.name in self._seen:
                continue
            self._seen.add(path.name)
            try:
                duration = ff.probe(path)["duration"] or float(self.segment_seconds)
            except Exception:
                duration = float(self.segment_seconds)
            new.append((path, duration))
        if not new:
            return []

        # The newest finished segment ended about now; earlier ones in this
        # batch ended before it. If that lines up with the previous segment,
        # chain onto it exactly so the timeline has no gaps or overlaps.
        now = time.time()
        cursor = now - sum(d for _, d in new)
        prev_end = self.ring.latest_end()
        if prev_end and abs(cursor - prev_end) < 5:
            cursor = prev_end
        done: list[Segment] = []
        for path, duration in new:
            segment = Segment(path, cursor, cursor + duration)
            cursor += duration
            for old in self.ring.add(segment):
                old.path.unlink(missing_ok=True)
            done.append(segment)
        self._last_new_segment = now
        return done

    def stalled(self, timeout_s: float = 45) -> bool:
        """True when the recording process died or stopped writing video.

        Judged by the newest file's modified time, not by when this program
        last looked. After a pause in this program the files are still fresh,
        and restarting a healthy recorder would throw away its buffer.
        """
        if not self.alive():
            return True
        newest = max((f.stat().st_mtime for f in self.out_dir.glob(f"r{self._run}_*.ts")),
                     default=self._started_at)
        return time.time() - max(newest, self._started_at) > timeout_s

    def restart(self) -> None:
        """Start over after a stall. The pieces recorded so far are kept."""
        self.restarts += 1
        log.warning("restarting recorder for %s (restart %d)", self.url, self.restarts)
        self.stop()
        self.start()


def snapshot(ring: RingBuffer, t0: float, t1: float, out_path: Path) -> tuple[Path, float] | None:
    """Join the segments covering [t0, t1] into one file without re-encoding.

    Returns the file and the wall-clock time of its first frame, or None if
    the buffer does not cover the range.
    """
    segments = ring.between(t0, t1)
    if not segments:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    list_file = out_path.with_suffix(".txt")
    list_file.write_text("".join(f"file '{s.path.resolve().as_posix()}'\n" for s in segments),
                         encoding="utf-8")
    ff.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
            "-i", str(list_file), "-c", "copy", "-movflags", "+faststart", str(out_path)], timeout=60)
    list_file.unlink(missing_ok=True)
    return out_path, segments[0].wall_start


async def wait_for_coverage(ring: RingBuffer, until_ts: float, timeout_s: float = 40) -> bool:
    """Wait until the buffer holds video up to `until_ts` (the post-roll)."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if ring.latest_end() >= until_ts:
            return True
        await asyncio.sleep(0.5)
    return ring.latest_end() >= until_ts - 3
