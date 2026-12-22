"""Decides which moments are worth the AI editor's time.

Live sessions and replay share this class, so an offline test takes exactly
the decisions a live stream would. It never reads the clock: the caller passes
the time in, which is real time when live and recorded time in a replay.

A detector peak is only a candidate. It needs evidence that something
entertaining happened, from independent sources: viewers clipping it, the
streamer reacting out loud, a voice spike, chat reacting, or a sharp change on
screen. "Clip that" or several viewer clips pass on their own, otherwise two
signals must agree.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

from .config import Config
from .detect import MomentDetector, MomentTrigger, calibrate_threshold
from .live_transcript import RollingTranscript
from .pipeline.process import MomentJob
from .signals import SignalEngine
from .util.log import get_logger
from .watch import LiveStatus

log = get_logger("gate")
VIEWER_WINDOW = (-15, 75)      # viewer clips made this long before/after a peak count for it
VIEWER_CLUSTER_S = 90
CUE_WINDOW = (-12, 8)
REQUEST_WINDOW = (-20, 10)
NEAR_S = 5
CONTEXT_S = 120
CALIBRATE_EVERY_S = 600


def parse_time(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


class MomentGate:
    def __init__(self, status: LiveStatus, cfg: Config, *, started: float, stats: Counter | None = None,
                 min_age_s: int | None = None):
        s = cfg.settings
        self.status = status
        self.cfg = cfg
        self.label = status.key
        self.started = started
        self.lag = s.buffer.segment_seconds + 4
        self.stats = stats if stats is not None else Counter()
        self.engine = SignalEngine(cfg.hype_tokens, s.detection.weights, s.detection.baseline_window_s)
        self.detector = MomentDetector(
            status.threshold or s.detection.default_threshold, s.detection.settle_seconds,
            s.detection.cooldown_seconds, s.detection.min_session_age_s if min_age_s is None else min_age_s)
        self.transcript = RollingTranscript()
        self.chat_messages = 0
        self.last_hype = 0.0
        self._last_calibration = started
        self.viewer_clips: dict[str, dict] = {}     # id -> {"ts", "title", "views"}
        self._claimed_clips: set[str] = set()
        self._accepted: list[float] = []            # peaks that became candidates
        self._pending: list[float] = []             # peaks waiting for evidence
        self._clip_api_delay: float | None = None

    def tick(self, cursor: int) -> MomentTrigger | None:
        """Judge one second. Its audio, motion and chat must already be in."""
        # With no chat arriving, score on audio and motion alone.
        self.engine.has_chat = self.chat_messages > 0
        self.last_hype = self.engine.hype(cursor)
        chat_z, audio_z, motion_z = self.engine.z_scores(cursor)
        return self.detector.on_tick(cursor, self.last_hype,
                                     {"chat_z": chat_z, "audio_z": audio_z, "motion_z": motion_z})

    def maintain(self, cursor: int, now: float) -> None:
        """Recalibrate now and then, and forget what is too old to matter."""
        if now - self._last_calibration > CALIBRATE_EVERY_S and self.status.threshold is None:
            self._last_calibration = now
            d = self.cfg.settings.detection
            self.detector.threshold = calibrate_threshold(
                list(self.engine.hype_history.values()), d.default_threshold, d.max_triggers_per_hour)
        self.engine.prune(cursor - 1200)
        self.transcript.prune(cursor - 1200)
        self._accepted = [t for t in self._accepted if t > cursor - 1200]
        self.viewer_clips = {k: v for k, v in self.viewer_clips.items() if v["ts"] > cursor - 1800}

    # ---- viewer clips -------------------------------------------------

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
                         self.label, self._clip_api_delay)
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

    def viewer_triggers(self, now: float) -> list[MomentTrigger]:
        """Viewer clips no candidate explains become a candidate of their own."""
        ids = sorted((cid for cid in self.viewer_clips if cid not in self._claimed_clips),
                     key=lambda cid: self.viewer_clips[cid]["ts"])
        out: list[MomentTrigger] = []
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
            out.append(trigger)
        return out

    # ---- evidence ------------------------------------------------------

    def _near_candidate(self, peak: float) -> bool:
        gap = self.cfg.settings.detection.min_gap_seconds
        return any(abs(peak - t) < gap for t in self._accepted + self._pending)

    def evidence(self, peak: float, now: float) -> dict:
        """What says this moment is worth a look. Returns
        {"passed", "strong", "kinds", "lines", "viewer_titles"}."""
        sig = self.cfg.settings.signals
        d = self.cfg.settings.detection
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

    # ---- decisions -----------------------------------------------------

    def open_candidate(self, trigger: MomentTrigger) -> bool:
        """Start waiting for evidence. False: same moment as a recent candidate."""
        peak = float(trigger.peak_ts)
        if self._near_candidate(peak):
            self.stats["same_moment"] += 1
            log.info("%s: skipped, same moment as a recent candidate", self.label)
            return False
        self._pending.append(peak)
        return True

    def decide(self, trigger: MomentTrigger, now: float) -> tuple[str, dict]:
        """Judge the evidence once reactions had time to land. Returns
        ("passed" | "no_evidence" | "same_moment", evidence)."""
        peak = float(trigger.peak_ts)
        if peak in self._pending:
            self._pending.remove(peak)
        ev = self.evidence(peak, now)
        if not ev["passed"]:
            self.stats["no_evidence"] += 1
            log.info("%s: no clip, not enough evidence at peak (%s)", self.label,
                     ", ".join(ev["kinds"]) or "nothing but the detector")
            return "no_evidence", ev
        if self._near_candidate(peak):
            self.stats["same_moment"] += 1
            return "same_moment", ev
        self._accepted.append(peak)
        self.stats["candidates"] += 1
        log.info("%s: CANDIDATE (%s) %s", self.label, trigger.reason, " | ".join(ev["lines"]))
        return "passed", ev

    def candidate_fields(self, trigger: MomentTrigger, step: str, ev: dict | None = None) -> dict:
        """One row for the candidates table."""
        st = self.status
        return dict(streamer=st.streamer, platform=st.platform, handle=st.handle, category=st.category,
                    stream_title=st.title, peak_ts=float(trigger.peak_ts), hype_peak=trigger.peak_value,
                    trigger_reason=trigger.reason, components_json=trigger.components,
                    threshold=self.detector.threshold,
                    evidence_json={k: (ev or {}).get(k) for k in ("passed", "strong", "kinds", "lines")},
                    step=step)

    def make_job(self, trigger: MomentTrigger, path: Path, wall_start: float, evidence: dict | None,
                 **extra) -> MomentJob:
        """Everything the AI editor is told about a moment."""
        c = self.cfg.settings.clip
        st, comp, ev = self.status, trigger.components, evidence or {}
        t0, t1 = trigger.peak_ts - c.pre_roll_s, trigger.peak_ts + c.post_roll_s
        fields = dict(
            streamer=st.streamer, platform=st.platform, handle=st.handle, snapshot_path=path,
            peak_offset_s=max(0.0, trigger.peak_ts - wall_start), tier=st.priority,
            category=st.category, stream_title=st.title, hype_peak=trigger.peak_value,
            chat_z=comp.get("chat_z", 0.0), audio_z=comp.get("audio_z", 0.0),
            motion_z=comp.get("motion_z", 0.0),
            chat_sample=self.engine.chat.timeline(t0, t1, wall_start),
            moment_ts=float(trigger.peak_ts), reason=trigger.reason,
            signals=ev.get("lines", []), signal_kinds=ev.get("kinds", []), strong=ev.get("strong", False),
            viewer_titles=ev.get("viewer_titles", []),
            context_lines=self.transcript.lines(wall_start - CONTEXT_S, wall_start, wall_start))
        return MomentJob(**{**fields, **extra})
