"""Decides when a moment happened, from the per-second hype values."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MomentTrigger:
    """A hype peak: when it started, peaked and ended, and how high it got."""

    cross_ts: int
    peak_ts: int
    end_ts: int
    peak_value: float
    components: dict[str, float] = field(default_factory=dict)
    reason: str = "auto"


class MomentDetector:
    """A small state machine fed one hype value per second.

    idle -> candidate (hype crossed the threshold) -> emit a trigger once hype
    falls back or the reaction has had `settle_seconds` to play out.
    A cooldown stops one long moment from producing five clips. If a bigger
    peak arrives during the cooldown it is kept as a replacement, not dropped.
    """

    def __init__(self, threshold: float, settle_seconds: int = 6, cooldown_seconds: int = 90,
                 min_session_age_s: int = 120):
        self.threshold = threshold
        self.settle = settle_seconds
        self.cooldown = cooldown_seconds
        self.min_age = min_session_age_s
        self.session_start: int | None = None
        self.paused = False
        self._cross: int | None = None
        self._peak_ts = 0
        self._peak_val = 0.0
        self._peak_components: dict[str, float] = {}
        self._last_emit_ts: int | None = None
        self._last_emit_val = 0.0

    def on_tick(self, t: int, hype: float, components: dict[str, float] | None = None) -> MomentTrigger | None:
        """Feed one second of hype. Returns a trigger once a peak is over, else None."""
        if self.session_start is None:
            self.session_start = t
        if self.paused or t - self.session_start < self.min_age:
            return None

        if self._cross is None:
            if hype >= self.threshold:
                in_cooldown = self._last_emit_ts is not None and t - self._last_emit_ts < self.cooldown
                # During cooldown only a moment twice as big may start a candidate;
                # anything less is the same moment still going.
                if in_cooldown and hype < self._last_emit_val * 2.0:
                    return None
                self._cross, self._peak_ts, self._peak_val = t, t, hype
                self._peak_components = dict(components or {})
            return None

        if hype > self._peak_val:
            self._peak_ts, self._peak_val = t, hype
            self._peak_components = dict(components or {})

        fell_back = hype < self.threshold * 0.6
        settled = t - self._peak_ts >= self.settle
        too_long = t - self._cross >= 30
        if (fell_back and t - self._peak_ts >= 2) or settled or too_long:
            trigger = MomentTrigger(self._cross, self._peak_ts, t, self._peak_val, self._peak_components)
            self._last_emit_ts, self._last_emit_val = self._peak_ts, self._peak_val
            self._cross = None
            return trigger
        return None


def calibrate_threshold(hype_values: list[float], default_threshold: float,
                        max_triggers_per_hour: int = 6) -> float:
    """Pick a threshold from this channel's own hype history.

    Aim: about `max_triggers_per_hour` triggers. A moment keeps hype high for
    roughly 8 seconds, so allow that many seconds per hour above the line and
    take the matching percentile. Never go below the default.
    """
    if len(hype_values) < 300:
        return default_threshold
    allowed_fraction = (max_triggers_per_hour * 8) / 3600
    quantile = float(np.quantile(np.array(hype_values), 1 - allowed_fraction))
    return max(default_threshold, quantile)
