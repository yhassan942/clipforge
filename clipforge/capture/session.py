"""One live channel being watched: recorder + chat + signals + detector.

Detection runs a few seconds behind real time (`LAG`). Audio and motion are
only known once a segment finishes, so looking slightly into the past means
all three signals are present for every second that gets judged.

What counts as a moment is decided in gate.py, which replay uses too.
"""
from __future__ import annotations

import asyncio
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

from ..config import Config
from ..db import Database
from ..detect.detector import MomentTrigger
from ..detect.gate import MomentGate
from ..pipeline.process import MomentJob
from ..util import ffmpeg as ff
from ..util.log import get_logger
from ..watch import LiveStatus
from .chat import kick_chat, twitch_chat, youtube_chat
from .live_transcript import shared as live_transcriber
from .recorder import Recorder, snapshot, wait_for_coverage

log = get_logger("capture.session")
STALL_SECONDS = 15


def rfc3339(ts: float) -> str:
    """A time the way Twitch's API wants it."""
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ChannelSession(MomentGate):
    """One live channel being watched. It is a `MomentGate` that gets its data from a real stream."""

    def __init__(self, status: LiveStatus, cfg: Config, db: Database,
                 submit: Callable[[MomentJob], Awaitable[None]], *, twitch=None,
                 stats: Counter | None = None):
        super().__init__(status, cfg, started=time.time(), stats=stats)
        self.db = db
        self.submit = submit
        s = cfg.settings
        safe = f"{status.platform}_{status.handle.lower()}"
        self.dir: Path = cfg.path("buffers", f"{safe}_{int(time.time())}")
        self.recorder = Recorder(status.url, self.dir, segment_seconds=s.buffer.segment_seconds,
                                 ring_segments=s.buffer.ring_segments, max_height=s.buffer.max_height)
        self.session_id = db.insert("sessions", streamer=status.streamer, platform=status.platform,
                                    handle=status.handle, title=status.title, category=status.category,
                                    buffer_dir=str(self.dir), status="live", started_at=self.started)
        self._tasks: list[asyncio.Task] = []
        self._stopped = False
        self._quiet_until = 0.0
        self._jobs: set[asyncio.Task] = set()
        self.twitch = twitch
        self.listening = s.signals.live_transcript

    def _spawn(self, coro) -> None:
        """Run something beside the loops without waiting for it."""
        # Keep a reference so the task is not garbage-collected mid-run.
        task = asyncio.create_task(coro)
        self._jobs.add(task)
        task.add_done_callback(self._jobs.discard)

    def start(self) -> None:
        """Start recording and the loops that read it."""
        self.recorder.start()
        self._tasks = [asyncio.create_task(self._segments_loop(), name=f"seg-{self.status.key}"),
                       asyncio.create_task(self._chat_loop(), name=f"chat-{self.status.key}"),
                       asyncio.create_task(self._detect_loop(), name=f"detect-{self.status.key}")]
        if self._can_read_viewer_clips():
            self._tasks.append(asyncio.create_task(self._viewer_clips_loop(), name=f"vclips-{self.status.key}"))

    async def stop(self) -> None:
        """End the loops, then the recording, and close the session in the database."""
        self._stopped = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await asyncio.to_thread(self.recorder.stop)
        self.db.update("sessions", self.session_id, status="ended", ended_at=time.time())
        log.info("stopped watching %s", self.status.key)

    def _on_chat(self, ts: float, user: str, text: str) -> None:
        """Called for every chat message."""
        self.chat_messages += 1
        # Prefer the chat server's timestamp when it agrees with this machine's
        # clock. If the program stalls, queued messages then keep their real
        # times instead of all landing on the second they were processed,
        # which looked like a huge chat spike.
        now = time.time()
        self.engine.add_chat(ts if abs(now - ts) < 30 else now, text, user)

    async def _chat_loop(self) -> None:
        """Read the chat of whichever platform this is."""
        st = self.status
        if st.platform == "twitch":
            await twitch_chat(st.handle, self._on_chat)
        elif st.platform == "kick":
            await kick_chat(st.handle, self._on_chat)
        elif st.platform == "youtube":
            await youtube_chat(st.url, self._on_chat)

    async def _segments_loop(self) -> None:
        """Pick up finished segments and extract their audio and motion signals."""
        while not self._stopped:
            try:
                for seg in await asyncio.to_thread(self.recorder.poll_new_segments):
                    if self.listening:
                        live_transcriber().submit(self.status.key, seg.path, seg.wall_start, self.transcript.add)
                    audio = await asyncio.to_thread(ff.audio_loudness_per_second, seg.path)
                    # Keyframes only: a full decode of every 1080p60 segment
                    # cost about a CPU core per stream and froze the machine.
                    duration = max(1.0, seg.wall_end - seg.wall_start)
                    motion = await asyncio.to_thread(ff.motion_per_second, seg.path, duration=duration)
                    self.engine.add_audio(int(seg.wall_start), audio)
                    self.engine.add_motion(int(seg.wall_start), motion)
                if self.recorder.stalled():
                    await asyncio.to_thread(self.recorder.restart)
                    await asyncio.sleep(10)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("%s segment loop error: %s", self.status.key, exc)
            await asyncio.sleep(1)

    async def _detect_loop(self) -> None:
        """Once a second: work out the hype, a little behind real time, and follow up on what it finds."""
        cursor = int(time.time()) - self.lag
        while not self._stopped:
            try:
                target = int(time.time()) - self.lag
                if target - cursor > STALL_SECONDS:
                    # The program was frozen (or the machine slept). Signals for the
                    # gap are unreliable, so skip it and hold off detecting
                    # until fresh audio and video have arrived.
                    log.warning("%s: detection fell %ds behind; skipping the gap", self.status.key, target - cursor)
                    cursor = target
                    self._quiet_until = time.time() + self.lag + 20
                while cursor < target:
                    cursor += 1
                    trigger = self.tick(cursor)
                    if trigger and time.time() >= self._quiet_until:
                        self._spawn(self._consider(trigger))
                self.maintain(cursor, time.time())
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("%s detect loop error: %s", self.status.key, exc)
            await asyncio.sleep(1)

    # ---- viewer clips -------------------------------------------------

    def _can_read_viewer_clips(self) -> bool:
        """Only Twitch lets us see the clips viewers make."""
        return (self.cfg.settings.signals.viewer_clips and self.status.platform == "twitch"
                and bool(self.status.user_id) and self.twitch is not None
                and getattr(self.twitch, "configured", False))

    async def _viewer_clips_loop(self) -> None:
        """Poll the clips viewers make. Several clips of the same minute is
        the best evidence there is: real people found it worth saving."""
        poll = self.cfg.settings.signals.viewer_clip_poll_s
        while not self._stopped:
            try:
                since = max(self.started - 60, time.time() - 600)
                items = await self.twitch.clips(self.status.user_id, rfc3339(since))
                fresh = self.add_viewer_clips(items, time.time())
                if fresh:
                    log.info("%s: %d new viewer clip(s): %s", self.status.key, len(fresh),
                             "; ".join(c["title"][:40] for c in fresh[:3]))
                    self._check_viewer_clusters()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("%s viewer clips poll failed: %s", self.status.key, exc)
            await asyncio.sleep(poll)

    def _check_viewer_clusters(self) -> None:
        """Several viewers clipping the same seconds is a moment too, even without a hype peak."""
        for trigger in self.viewer_triggers(time.time()):
            self._spawn(self._consider(trigger))

    async def _consider(self, trigger: MomentTrigger) -> None:
        """Wait for reactions to land, then clip only if the evidence agrees."""
        if not self.open_candidate(trigger):
            self._record(trigger, "same_moment")
            return
        try:
            wait = trigger.peak_ts + self.cfg.settings.signals.evidence_wait_s - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
        except asyncio.CancelledError:
            self._pending.remove(float(trigger.peak_ts))
            raise
        step, ev = self.decide(trigger, time.time())
        cid = self._record(trigger, step, ev)
        if step == "passed":
            ev["candidate_id"] = cid
            await self._handle_trigger(trigger, evidence=ev)

    def _record(self, trigger: MomentTrigger, step: str, ev: dict | None = None) -> int:
        """Save a possible moment, kept or not, and return its row id."""
        return self.db.insert("candidates", source="live", session_id=self.session_id,
                              **self.candidate_fields(trigger, step, ev))

    async def _handle_trigger(self, trigger: MomentTrigger, force: bool = False,
                              evidence: dict | None = None) -> None:
        """Cut a snapshot around the moment and hand it to the clip pipeline."""
        c = self.cfg.settings.clip
        st = self.status
        cid = (evidence or {}).get("candidate_id") or self._record(trigger, "passed", evidence)
        t0, t1 = trigger.peak_ts - c.pre_roll_s, trigger.peak_ts + c.post_roll_s
        moment_id = self.db.insert("moments", session_id=self.session_id, peak_ts=trigger.peak_ts,
                                   hype_peak=trigger.peak_value, components_json=trigger.components,
                                   reason=trigger.reason, status="queued")
        log.info("MOMENT on %s: hype %.1f %s", st.key, trigger.peak_value, trigger.components)
        await wait_for_coverage(self.recorder.ring, t1)
        out = self.cfg.path("snapshots", f"{st.handle.lower()}_{int(trigger.peak_ts)}.mp4")
        try:
            result = await asyncio.to_thread(snapshot, self.recorder.ring, t0, t1, out)
        except Exception as exc:
            log.error("snapshot failed for %s: %s", st.key, exc)
            result = None
        if not result:
            self.db.update("moments", moment_id, status="error")
            self.db.update("candidates", cid, step="snapshot_failed", moment_id=moment_id)
            return
        path, wall_start = result
        job = self.make_job(trigger, path, wall_start, evidence, moment_id=moment_id, candidate_id=cid, force=force)
        self.db.update("candidates", cid, step="queued", moment_id=moment_id, job_json=job.to_json())
        await self.submit(job)

    async def manual_clip(self, last_seconds: float = 40) -> None:
        """Clip the last N seconds right now (the !clip command)."""
        now = int(time.time())
        post = self.cfg.settings.clip.post_roll_s
        trigger = MomentTrigger(now, int(now - post), now, 99.0, reason="manual")
        await self._handle_trigger(trigger, force=True)

    def summary(self) -> str:
        """One line on how this stream is doing, for the log and `!status`."""
        mins = (time.time() - self.started) / 60
        listening = "on" if self.listening and live_transcriber().enabled else "off"
        return (f"{self.status.streamer} ({self.status.platform}) {mins:.0f}m | hype {self.last_hype:.1f} / "
                f"threshold {self.detector.threshold:.1f} | chat msgs {self.chat_messages} | "
                f"viewer clips {len(self.viewer_clips)} | listening {listening} | "
                f"segments {len(self.recorder.ring.segments)} | restarts {self.recorder.restarts}")
