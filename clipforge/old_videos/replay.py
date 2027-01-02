"""Runs recorded footage through the live path, on the footage's own clock.

Two uses: testing without waiting for a stream, and clipping a VOD you missed.
Segments, chat and viewer clips are handed to the same MomentGate a live
session uses, at the time they would have arrived, so the decisions match.
A source is a video file or a folder of recorded segments (data/buffers/...).
"""
from __future__ import annotations

import heapq
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..capture.chat import load_chat_file
from ..capture.recorder import RingBuffer, Segment, snapshot
from ..config import Config
from ..db import Database
from ..detect.detector import MomentTrigger
from ..detect.gate import MomentGate, parse_time
from ..detect.signals import SignalEngine
from ..pipeline import transcribe as tr
from ..pipeline.process import MomentJob, process_moment
from ..pipeline.rank import NotJudged
from ..pipeline.transcribe import Word
from ..util import ffmpeg as ff
from ..util.log import get_logger
from ..watch import LiveStatus

log = get_logger("old_videos.replay")
VIEWER_API_DELAY_S = 30      # a viewer clip reaches the API about this long after it is made


@dataclass
class SegmentSignals:
    """What was measured in one piece of a recording."""

    start: float
    end: float
    audio: list[float]
    motion: list[float]
    words: list[Word]


@dataclass
class Recording:
    """Footage with its signals, ready to run through the live path."""

    name: str
    status: LiveStatus
    segments: list[SegmentSignals]
    files: list[Segment] = field(default_factory=list)     # empty when `video` is one file
    video: Path | None = None
    chat: list[tuple] = field(default_factory=list)        # (ts, text) or (ts, text, user)
    viewer_clips: list[dict] = field(default_factory=list)

    @property
    def start(self) -> float:
        """When the footage starts."""
        return self.segments[0].start

    @property
    def end(self) -> float:
        """When the footage ends."""
        return self.segments[-1].end

    def footage_start(self, t0: float, t1: float) -> float:
        """Wall time of the first frame `cut` will return."""
        if self.video:
            return max(0.0, t0)
        return next((s.wall_start for s in self.files if s.wall_end > t0 and s.wall_start < t1), t0)

    def cut(self, t0: float, t1: float, out: Path) -> Path | None:
        """Cut a stretch out of it, from one video file or from the recorded pieces."""
        if self.video:
            out.parent.mkdir(parents=True, exist_ok=True)
            ff.cut(self.video, out, max(0.0, t0), t1 - max(0.0, t0))
            return out
        ring = RingBuffer(len(self.files) or 1)
        ring.segments = self.files
        result = snapshot(ring, t0, t1, out)
        return result[0] if result else None


@dataclass
class Decision:
    """What the free steps said about one possible moment."""

    trigger: MomentTrigger
    step: str                  # "passed" | "no_evidence" | "same_moment"
    evidence: dict
    fields: dict               # row for the candidates table
    job: MomentJob             # snapshot_path is filled in when the footage is cut


# ---- loading ----------------------------------------------------------------

def segment_times(folder: Path) -> list[Segment]:
    """Put recorded segments back on the wall clock. A file's modified time is
    when it finished; like the recorder, chain onto the previous segment when
    the two agree within 5 seconds."""
    # By number, not by name: the tenth restart's "r10_" sorts before "r1_".
    files = sorted(folder.glob("r*_*.ts"), key=lambda p: [int(n) for n in p.stem[1:].split("_")])
    with ThreadPoolExecutor(4) as pool:
        durations = list(pool.map(lambda p: ff.probe(p)["duration"] or 10.0, files))
    out: list[Segment] = []
    for path, duration in zip(files, durations):
        start = path.stat().st_mtime - duration
        if out and abs(start - out[-1].wall_end) < 5:
            start = out[-1].wall_end
        out.append(Segment(path, start, start + duration))
    return out


def load_folder(folder: Path, status: LiveStatus, cache: Path | None = None) -> Recording:
    """A recorder folder. Signals and speech are measured once, then cached."""
    segments = segment_times(folder)
    if not segments:
        raise ValueError(f"no segments in {folder}")
    cache_file = cache / f"{folder.name}.json" if cache else None
    if cache_file and cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        def measure(seg: Segment) -> dict:
            duration = max(1.0, seg.wall_end - seg.wall_start)
            return {"audio": [float(v) for v in ff.audio_loudness_per_second(seg.path)],
                    "motion": [float(v) for v in ff.motion_per_second(seg.path, duration=duration)]}
        with ThreadPoolExecutor(4) as pool:
            raw = list(pool.map(measure, segments))
        for item, seg in zip(raw, segments):
            words = tr.transcribe_audio(tr.decode_audio(seg.path), low_priority=True).words
            item["words"] = [[w.w, w.start, w.end, w.prob] for w in words]
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(raw), encoding="utf-8")
    if len(raw) != len(segments):
        raise ValueError(f"{cache_file} does not match {folder}; delete it and try again")
    signals = [SegmentSignals(s.wall_start, s.wall_end, r["audio"], r["motion"], [Word(*w) for w in r["words"]])
               for s, r in zip(segments, raw)]
    return Recording(folder.name, status, signals, files=segments)


def load_video(video: Path, status: LiveStatus, chat: list[tuple], cfg: Config) -> Recording:
    """One file, seen as the 10 second segments a live recorder would write."""
    step = cfg.settings.buffer.segment_seconds
    audio, motion = ff.audio_loudness_per_second(video), ff.motion_per_second(video)
    n = max(len(audio), len(motion))
    try:
        samples = tr.decode_audio(video)
    except Exception as exc:
        log.warning("no speech signals, could not decode the audio: %s", exc)
        samples = np.zeros(0, dtype=np.float32)
    segments = []
    for a in range(0, n, step):
        piece = samples[a * 16000:(a + step) * 16000]
        words = []
        if len(piece) and cfg.settings.signals.live_transcript:
            words = tr.transcribe_audio(piece, low_priority=True).words
        segments.append(SegmentSignals(a, min(a + step, n), list(audio[a:a + step]), list(motion[a:a + step]), words))
    return Recording(video.stem, status, segments, video=video, chat=chat)


# ---- the simulated session ---------------------------------------------------

def simulate(rec: Recording, cfg: Config, *, min_age_s: int | None = None) -> tuple[MomentGate, list[Decision]]:
    """Play a recording through the gate, second by second, giving it only
    what a live session would have had at that time."""
    s = cfg.settings
    gate = MomentGate(rec.status, cfg, started=rec.start, min_age_s=min_age_s)
    segments = sorted(rec.segments, key=lambda x: x.end)
    chat = sorted(rec.chat, key=lambda m: m[0])
    si = ci = 0
    waiting: list[tuple[float, int, MomentTrigger]] = []
    decisions: list[Decision] = []
    order = itertools.count()          # breaks ties, so results never depend on comparing triggers

    def decided(trigger: MomentTrigger, step: str, ev: dict) -> None:
        """Note the outcome of one possible moment."""
        t0, t1 = trigger.peak_ts - s.clip.pre_roll_s, trigger.peak_ts + s.clip.post_roll_s
        job = gate.make_job(trigger, Path(), rec.footage_start(t0, t1), ev)
        decisions.append(Decision(trigger, step, ev, gate.candidate_fields(trigger, step, ev), job))

    def consider(trigger: MomentTrigger) -> None:
        """Hold a peak back until its evidence would be in, like a live session does."""
        if gate.open_candidate(trigger):
            heapq.heappush(waiting, (trigger.peak_ts + s.signals.evidence_wait_s, next(order), trigger))
        else:
            decided(trigger, "same_moment", {})

    now = int(rec.start)
    last = int(rec.end) + gate.lag
    while now <= last or waiting:
        while si < len(segments) and segments[si].end <= now:
            seg = segments[si]
            gate.engine.add_audio(int(seg.start), np.asarray(seg.audio))
            gate.engine.add_motion(int(seg.start), np.asarray(seg.motion))
            if s.signals.live_transcript:
                gate.transcript.add(seg.start, seg.words)
            si += 1
        while ci < len(chat) and chat[ci][0] <= now:
            ts, text, *user = chat[ci]
            gate.chat_messages += 1
            gate.engine.add_chat(ts, text, user[0] if user else "")
            ci += 1
        cursor = now - gate.lag
        if int(rec.start) <= cursor <= rec.end:
            trigger = gate.tick(cursor)
            if trigger:
                consider(trigger)
        if s.signals.viewer_clips and rec.viewer_clips and (now - int(rec.start)) % s.signals.viewer_clip_poll_s == 0:
            # Live never asks for clips made more than a minute before it started watching.
            ready = [c for c in rec.viewer_clips
                     if rec.start - 60 <= parse_time(c["created_at"]) <= now - VIEWER_API_DELAY_S]
            if gate.add_viewer_clips(ready, now):
                for trigger in gate.viewer_triggers(now):
                    consider(trigger)
        while waiting and waiting[0][0] <= now:
            trigger = heapq.heappop(waiting)[2]
            decided(trigger, *gate.decide(trigger, now))
        gate.maintain(cursor, now)
        now += 1
    return gate, sorted(decisions, key=lambda d: d.trigger.peak_ts)


def _file_min_age(rec: Recording, cfg: Config) -> int:
    """How long to warm up before the first moment."""
    # A short file has no long warm-up to give away.
    return min(cfg.settings.detection.min_session_age_s, int(rec.end - rec.start) // 4)


def find_moments(video: Path, chat: list[tuple], cfg: Config) -> tuple[list[MomentTrigger], SignalEngine]:
    """Every detector trigger in a file, whatever the gate decided."""
    rec = load_video(video, LiveStatus(video.stem, "file", video.stem), chat, cfg)
    gate, decisions = simulate(rec, cfg, min_age_s=_file_min_age(rec, cfg))
    return [d.trigger for d in decisions], gate.engine


async def replay_file(video: Path, cfg: Config, db: Database, *, streamer: str, chat_path: Path | None = None,
                      top: int = 10, category: str = "", platform: str = "file",
                      force: bool = False) -> list[dict]:
    """Clip a video file or a recorder folder as if it were live: the `top`
    strongest moments that pass the gate. `force` also renders moments the gate
    or the editor would drop. Returns the clip rows."""
    chat = load_chat_file(chat_path) if chat_path else []
    status = LiveStatus(streamer, platform, video.stem, category=category, title=video.stem)
    if video.is_dir():
        rec = load_folder(video, status)
        rec.chat = [(rec.start + ts, text) for ts, text in chat]
        _, decisions = simulate(rec, cfg)
    else:
        rec = load_video(video, status, chat, cfg)
        _, decisions = simulate(rec, cfg, min_age_s=_file_min_age(rec, cfg))
    ids = {id(d): db.insert("candidates", source="replay", **d.fields) for d in decisions}
    picked = [d for d in decisions if d.step == "passed" or (force and d.step == "no_evidence")]
    log.info("%d candidates, %d past the gate", len(decisions), sum(d.step == "passed" for d in decisions))
    picked = sorted(picked, key=lambda d: -d.trigger.peak_value)[:top]
    c = cfg.settings.clip
    clips: list[dict] = []
    run = f"replay-{time.time()}"
    for i, d in enumerate(sorted(picked, key=lambda d: d.trigger.peak_ts)):
        peak = d.trigger.peak_ts
        job = d.job
        job.snapshot_path = rec.cut(peak - c.pre_roll_s, peak + c.post_roll_s,
                                    cfg.path("snapshots", f"{rec.name}_{peak}.mp4"))
        if job.snapshot_path is None:
            db.update("candidates", ids[id(d)], step="snapshot_failed")
            continue
        # Distinct fake timestamps keep each clip in its own output folder.
        job.footage_ts, job.run = float(peak), run
        job.moment_ts, job.reason, job.force, job.candidate_id = time.time() + i, "replay", force, ids[id(d)]
        try:
            clip = await process_moment(job, cfg, db)
        except NotJudged as exc:
            log.warning("moment at %ds not rendered, the AI editor gave no verdict: %s", peak, exc)
            db.update("candidates", ids[id(d)], step="unjudged", reason=str(exc)[:500])
            continue
        if clip:
            clips.append(clip)
    return clips
