"""One live channel being watched: recorder + chat + signals + detector.

Detection runs a few seconds behind real time (`LAG`). Audio and motion are
only known once a segment finishes, so looking slightly into the past means
all three signals are present for every second that gets judged.

A detector peak is only a candidate. Before any GPU time is spent, the
session waits a few seconds and checks for evidence that something
entertaining happened, from independent sources:
- viewers clipping it themselves (Twitch clips API),
- the streamer reacting out loud ("clip that", "no way", laughing),
- the streamer's voice spiking,
- chat reacting (laughing or shocked, not just typing fast),
- a sharp change on screen.
"Clip that" or several viewer clips at once pass on their own. Otherwise
two signals must agree. Viewer clips can also start a candidate by
themselves, which catches moments the detector missed.
"""
from __future__ import annotations

import asyncio
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

from .capture import Recorder, snapshot, wait_for_coverage
from .chat import kick_chat, twitch_chat, youtube_chat
from .config import Config
from .db import Database
from .detect import MomentDetector, MomentTrigger, calibrate_threshold
from .live_transcript import RollingTranscript, shared as live_transcriber
from .pipeline.process import MomentJob
from .signals import SignalEngine
from .util import ffmpeg as ff
from .util.log import get_logger
from .watch import LiveStatus

log = get_logger("session")
STALL_SECONDS = 15
VIEWER_WINDOW = (-15, 75)      # viewer clips made this long before/after a peak count for it
VIEWER_CLUSTER_S = 90
CUE_WINDOW = (-12, 8)
REQUEST_WINDOW = (-20, 10)
NEAR_S = 5
CONTEXT_S = 120


def parse_time(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def rfc3339(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ChannelSession:
    def __init__(self, status: LiveStatus, cfg: Config, db: Database,
                 submit: Callable[[MomentJob], Awaitable[None]], *, twitch=None,
                 stats: Counter | None = None):
        self.status = status
        self.cfg = cfg
        self.db = db
        self.submit = submit
        s = cfg.settings
        self.lag = s.buffer.segment_seconds + 4
        safe = f"{status.platform}_{status.handle.lower()}"
        self.dir: Path = cfg.path("buffers", f"{safe}_{int(time.time())}")
        self.recorder = Recorder(status.url, self.dir, segment_seconds=s.buffer.segment_seconds,
                                 ring_segments=s.buffer.ring_segments, max_height=s.buffer.max_height)
        self.engine = SignalEngine(cfg.hype_tokens, s.detection.weights, s.detection.baseline_window_s)
        self.detector = MomentDetector(
            status.threshold or s.detection.default_threshold, s.detection.settle_seconds,
            s.detection.cooldown_seconds, s.detection.min_session_age_s)
        self.started = time.time()
        self.chat_messages = 0
        self.last_hype = 0.0
        self.session_id = db.insert("sessions", streamer=status.streamer, platform=status.platform,
                                    handle=status.handle, title=status.title, category=status.category,
                                    buffer_dir=str(self.dir), status="live", started_at=self.started)
        self._tasks: list[asyncio.Task] = []
        self._stopped = False
        self._quiet_until = 0.0
        self._jobs: set[asyncio.Task] = set()
        self.twitch = twitch
        self.stats = stats if stats is not None else Counter()
        self.transcript = RollingTranscript()
        self.listening = s.signals.live_transcript
        self.viewer_clips: dict[str, dict] = {}     # id -> {"ts", "title", "views"}
        self._claimed_clips: set[str] = set()
        self._accepted: list[float] = []            # peaks that became candidates
        self._pending: list[float] = []             # peaks waiting for evidence
        self._clip_api_delay: float | None = None

    def _spawn(self, coro) -> None:
        # Keep a reference so the task is not garbage-collected mid-run.
        task = asyncio.create_task(coro)
        self._jobs.add(task)
        task.add_done_callback(self._jobs.discard)

    def start(self) -> None:
        self.recorder.start()
        self._tasks = [asyncio.create_task(self._segments_loop(), name=f"seg-{self.status.key}"),
                       asyncio.create_task(self._chat_loop(), name=f"chat-{self.status.key}"),
                       asyncio.create_task(self._detect_loop(), name=f"detect-{self.status.key}")]
        if self._can_read_viewer_clips():
            self._tasks.append(asyncio.create_task(self._viewer_clips_loop(), name=f"vclips-{self.status.key}"))

    async def stop(self) -> None:
        self._stopped = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await asyncio.to_thread(self.recorder.stop)
        self.db.update("sessions", self.session_id, status="ended", ended_at=time.time())
        log.info("stopped watching %s", self.status.key)

    def _on_chat(self, ts: float, user: str, text: str) -> None:
        self.chat_messages += 1
        # Prefer the chat server's timestamp when it agrees with this machine's
        # clock. If the program stalls, queued messages then keep their real
        # times instead of all landing on the second they were processed,
        # which looked like a huge chat spike.
        now = time.time()
        self.engine.add_chat(ts if abs(now - ts) < 30 else now, text, user)

    async def _chat_loop(self) -> None:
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
        cursor = int(time.time()) - self.lag
        last_calibration = time.time()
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
                    # With no chat arriving, score on audio and motion alone.
                    self.engine.has_chat = self.chat_messages > 0
                    hype = self.engine.hype(cursor)
                    self.last_hype = hype
                    chat_z, audio_z, motion_z = self.engine.z_scores(cursor)
                    trigger = self.detector.on_tick(
                        cursor, hype, {"chat_z": chat_z, "audio_z": audio_z, "motion_z": motion_z})
                    if trigger and time.time() >= self._quiet_until:
                        self._spawn(self._consider(trigger))
                if time.time() - last_calibration > 600 and self.status.threshold is None:
                    last_calibration = time.time()
                    d = self.cfg.settings.detection
                    self.detector.threshold = calibrate_threshold(
                        list(self.engine.hype_history.values()), d.default_threshold, d.max_triggers_per_hour)
                self.engine.prune(cursor - 1200)
                self.transcript.prune(cursor - 1200)
                self._accepted = [t for t in self._accepted if t > cursor - 1200]
                self.viewer_clips = {k: v for k, v in self.viewer_clips.items() if v["ts"] > cursor - 1800}
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("%s detect loop error: %s", self.status.key, exc)
            await asyncio.sleep(1)

    # ---- viewer clips -------------------------------------------------

    def _can_read_viewer_clips(self) -> bool:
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

    def add_viewer_clips(self, items: list[dict], now: float) -> list[dict]:
        fresh = []
        for item in items:
            cid = item.get("id")
            if not cid or cid in self.viewer_clips:
                continue
            try:
                ts = parse_time(item["created_at"])
            except (KeyError, ValueError):
                continue
            clip = {"ts": ts, "title": item.get("title", "").strip(), "views": int(item.get("view_count", 0))}
            self.viewer_clips[cid] = clip
            fresh.append(clip)
            if self._clip_api_delay is None:
                self._clip_api_delay = now - ts
                log.info("%s: viewer clips show up in the API about %.0fs after they are made",
                         self.status.key, self._clip_api_delay)
        return fresh

    def viewer_baseline(self, now: float) -> float:
        """Usual viewer clips per 90 seconds on this stream, from clips more
        than 2 minutes old (so a burst does not raise its own bar)."""
        lo, hi = max(self.started - 60, now - 1200), now - 120
        if hi - lo < 300:
            return 0.0
        n = sum(1 for c in self.viewer_clips.values() if lo <= c["ts"] < hi)
        return n / ((hi - lo) / VIEWER_CLUSTER_S)

    def viewer_strength(self, n: int, now: float) -> str | None:
        sig = self.cfg.settings.signals
        base = self.viewer_baseline(now)
        if n >= max(sig.viewer_clip_consensus, 3 * base):
            return "strong"
        if n >= max(1, 2 * base):
            return "weak"
        return None

    def viewers_near(self, peak: float) -> list[dict]:
        return sorted((c for c in self.viewer_clips.values()
                       if peak + VIEWER_WINDOW[0] <= c["ts"] <= peak + VIEWER_WINDOW[1]), key=lambda c: c["ts"])

    def _check_viewer_clusters(self) -> None:
        """Viewer clips no candidate explains become a candidate of their own."""
        ids = sorted((cid for cid in self.viewer_clips if cid not in self._claimed_clips),
                     key=lambda cid: self.viewer_clips[cid]["ts"])
        now = time.time()
        while ids:
            first = self.viewer_clips[ids[0]]["ts"]
            group = [cid for cid in ids if self.viewer_clips[cid]["ts"] <= first + VIEWER_CLUSTER_S]
            ids = ids[len(group):]
            peak = first - 6        # people hit "clip" a few seconds after the moment
            if self._near_candidate(peak):
                self._claimed_clips.update(group)
                continue
            if not self.viewer_strength(len(group), now):
                continue
            if peak < now - self.cfg.settings.buffer.ring_segments * self.cfg.settings.buffer.segment_seconds + 60:
                self._claimed_clips.update(group)        # already out of the buffer
                continue
            self._claimed_clips.update(group)
            self.stats["viewer_clip_triggers"] += 1
            trigger = MomentTrigger(int(peak) - 2, int(peak), int(peak) + 2, self.last_hype,
                                    components={"viewer_clips": len(group)}, reason="viewer_clips")
            self._spawn(self._consider(trigger))

    # ---- evidence ------------------------------------------------------

    def _near_candidate(self, peak: float) -> bool:
        gap = self.cfg.settings.detection.min_gap_seconds
        return any(abs(peak - t) < gap for t in self._accepted + self._pending)

    def evidence(self, peak: float, now: float | None = None) -> dict:
        """What says this moment is worth a look. Returns
        {"passed", "strong", "kinds", "lines", "viewer_titles"}."""
        sig = self.cfg.settings.signals
        d = self.cfg.settings.detection
        now = time.time() if now is None else now
        kinds: list[str] = []
        lines: list[str] = []
        strong = False

        clips = self.viewers_near(peak)
        level = self.viewer_strength(len(clips), now) if clips else None
        if level:
            kinds.append("viewer_clips")
            strong |= level == "strong"
            lines.append(f"{len(clips)} viewer(s) clipped this themselves "
                         f"(this stream usually gets {self.viewer_baseline(now):.1f} per 90s)")

        cues = self.transcript.find_cues(peak + REQUEST_WINDOW[0], peak + REQUEST_WINDOW[1])
        requests = [c for c in cues if c.kind == "clip_request"]
        reactions = [c for c in cues if c.kind == "reaction" and peak + CUE_WINDOW[0] <= c.ts <= peak + CUE_WINDOW[1]]
        if requests:
            kinds.append("clip_request")
            strong = True
            lines.append(f'the streamer said "{requests[0].phrase}"')
        if reactions:
            kinds.append("speech")
            phrases = list(dict.fromkeys(c.phrase for c in reactions))[:4]
            lines.append("the streamer reacted: " + ", ".join(f'"{p}"' for p in phrases))

        zs = [self.engine.z_scores(int(peak) + k) for k in range(-NEAR_S, NEAR_S + 1)]
        voice = max((z[1] for z in zs), default=0.0)
        motion = max((z[2] for z in zs), default=0.0)
        chat_z = max((z[0] for z in zs), default=0.0)
        if voice >= sig.voice_z:
            kinds.append("voice")
            lines.append(f"the streamer got loud (loudness spike {voice:.1f})")
        share = self.engine.chat.reaction_share(int(peak)) if self.chat_messages else 0.0
        if share >= d.min_reaction_share and chat_z >= sig.chat_z:
            kinds.append("chat")
            lines.append(f"chat reacted: {share:.0%} of messages laughing or shocked (chat spike {chat_z:.1f})")
        if motion >= sig.motion_z:
            kinds.append("motion")
            lines.append(f"sharp change on screen (motion spike {motion:.1f})")

        passed = strong or len(kinds) >= sig.min_signals
        return {"passed": passed, "strong": strong, "kinds": kinds, "lines": lines,
                "viewer_titles": [c["title"] for c in clips if c["title"]]}

    async def _consider(self, trigger: MomentTrigger) -> None:
        """Wait for reactions to land, then clip only if the evidence agrees."""
        peak = float(trigger.peak_ts)
        if self._near_candidate(peak):
            self.stats["same_moment"] += 1
            log.info("%s: skipped, same moment as a recent candidate", self.status.key)
            return
        self._pending.append(peak)
        try:
            wait = peak + self.cfg.settings.signals.evidence_wait_s - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
            ev = self.evidence(peak)
        finally:
            self._pending.remove(peak)
        if not ev["passed"]:
            self.stats["no_evidence"] += 1
            log.info("%s: no clip, not enough evidence at peak (%s)", self.status.key,
                     ", ".join(ev["kinds"]) or "nothing but the detector")
            return
        if self._near_candidate(peak):
            self.stats["same_moment"] += 1
            return
        self._accepted.append(peak)
        self.stats["candidates"] += 1
        log.info("%s: CANDIDATE (%s) %s", self.status.key, trigger.reason, " | ".join(ev["lines"]))
        await self._handle_trigger(trigger, evidence=ev)

    async def _handle_trigger(self, trigger: MomentTrigger, force: bool = False,
                              evidence: dict | None = None) -> None:
        """Cut a snapshot around the moment and hand it to the clip pipeline."""
        c = self.cfg.settings.clip
        st = self.status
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
            return
        path, wall_start = result
        comp = trigger.components
        ev = evidence or {}
        await self.submit(MomentJob(
            streamer=st.streamer, platform=st.platform, handle=st.handle, snapshot_path=path,
            peak_offset_s=max(0.0, trigger.peak_ts - wall_start), tier=st.priority,
            category=st.category, stream_title=st.title, hype_peak=trigger.peak_value,
            chat_z=comp.get("chat_z", 0.0), audio_z=comp.get("audio_z", 0.0),
            motion_z=comp.get("motion_z", 0.0),
            chat_sample=self.engine.chat.timeline(t0, t1, wall_start),
            moment_ts=float(trigger.peak_ts), moment_id=moment_id, reason=trigger.reason, force=force,
            signals=ev.get("lines", []), signal_kinds=ev.get("kinds", []), strong=ev.get("strong", False),
            viewer_titles=ev.get("viewer_titles", []),
            context_lines=self.transcript.lines(wall_start - CONTEXT_S, wall_start, wall_start)))

    async def manual_clip(self, last_seconds: float = 40) -> None:
        """Clip the last N seconds right now (the !clip command)."""
        now = int(time.time())
        post = self.cfg.settings.clip.post_roll_s
        trigger = MomentTrigger(now, int(now - post), now, 99.0, reason="manual")
        await self._handle_trigger(trigger, force=True)

    def summary(self) -> str:
        mins = (time.time() - self.started) / 60
        listening = "on" if self.listening and live_transcriber().enabled else "off"
        return (f"{self.status.streamer} ({self.status.platform}) {mins:.0f}m | hype {self.last_hype:.1f} / "
                f"threshold {self.detector.threshold:.1f} | chat msgs {self.chat_messages} | "
                f"viewer clips {len(self.viewer_clips)} | listening {listening} | "
                f"segments {len(self.recorder.ring.segments)} | restarts {self.recorder.restarts}")
