"""Turns chat, audio and video into one "hype" number per second.

How it works: each raw signal is compared with its own recent history (the
last five minutes) and expressed as a z-score, meaning "how many times more
than normal is this second". Using each channel's own baseline is what lets
one detector work for a quiet streamer and a loud one alike.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

Z_CAP = 12.0
BOTS = {"nightbot", "streamelements", "streamlabs", "fossabot", "moobot", "wizebot", "soundalerts",
        "botrixoficial", "kickbot", "sery_bot"}
# Words people type when something actually happens on stream: laughing,
# shock, disbelief, "clip that". Streamer-specific emotes usually contain one
# of these fragments (KEKW, lacyLUL, OMEGALUL), hence the loose matching.
_REACTION = re.compile(
    r"\b(LOL|LMAO+|LMFAO+|ROFL|(?:HA){2,}H?|\w*KEK\w*|\w*LUL\w*|\w*OMEGA\w*|ICANT|IM DEAD|CRYING|"
    r"WTF|NO WAY|AINT NO WAY|OMG|OH MY GOD|HOLY|CLIP\w*|POG\w*|\w*MONKA\w*|AWARE|CAUGHT|COOKED)\b"
    r"|[?!]{2,}|^\?+$|[\U0001F602\U0001F923\U0001F62D\U0001F480\U0001F631\U0001F633]")
# Everyday words that are reactions only when they are nearly the whole message.
_WEAK_REACTION = re.compile(r"\b(WHAT|HUH|BRO|BRUH|NAH|DEAD|CRAZY|INSANE|YO|WILD|HELP|W|L)\b")
_EMOJI_OR_PUNCT = re.compile(r"[?!]{3,}|[\U0001F602\U0001F923\U0001F62D\U0001F480\U0001F631]")
# Channel business that floods chat without anything happening on screen.
_NOISE = re.compile(r"\b(SUBSCRIBED|GIFTED|GIFTING|RESUB\w*|RAID\w*|PRIME|HYPE TRAIN|GIVEAWAY|PREDICTION|POLL)\b")


def is_reaction(norm: str) -> bool:
    """True when a normalized chat message reads as a reaction to something
    that just happened (laughter, shock, disbelief)."""
    if _NOISE.search(norm):
        return False
    # Reactions are short bursts ("LMAO", "bro what", "NO WAY"). A longer
    # sentence that happens to contain "what" or "bro" is conversation.
    n_words = len(norm.split())
    if n_words > 4:
        return bool(_EMOJI_OR_PUNCT.search(norm))
    if _REACTION.search(norm):
        return True
    return n_words <= 2 and bool(_WEAK_REACTION.search(norm))
_REPEAT = re.compile(r"(.)\1{2,}")
_WORD = re.compile(r"[^\w\s?!\U0001F300-\U0001FAFF]")


def normalize_chat(text: str) -> str:
    """Uppercase, drop punctuation and collapse runs of 3+ letters to one,
    so "NOOOOO!!" and "nooo" both become "NO"."""
    text = _WORD.sub(" ", text.upper())
    text = _REPEAT.sub(r"\1", text)
    return " ".join(text.split())


def robust_z(history: np.ndarray, value: float, floor: float) -> float:
    """Z-score using median and MAD instead of mean and standard deviation.

    Why: past spikes inflate a standard deviation and hide the next spike.
    The median barely moves. `floor` stops a near-constant history from
    turning tiny wiggles into huge scores.
    """
    if len(history) < 20:
        return 0.0
    median = float(np.median(history))
    mad = float(np.median(np.abs(history - median))) * 1.4826
    return float(np.clip((value - median) / max(mad, floor), -Z_CAP, Z_CAP))


class ChatSignal:
    """Per-second chat activity: message rate, hype words and sameness."""

    def __init__(self, hype_tokens: dict[str, float]):
        # Normalize tokens the same way messages are normalized so they match.
        self.tokens = {normalize_chat(k): v for k, v in hype_tokens.items()}
        self.single = {k: v for k, v in self.tokens.items() if " " not in k}
        self.multi = {k: v for k, v in self.tokens.items() if " " in k}
        self.count: dict[int, int] = defaultdict(int)
        self.hype: dict[int, float] = defaultdict(float)
        self.texts: dict[int, list[str]] = defaultdict(list)
        self.reactions: dict[int, int] = defaultdict(int)

    def add(self, ts: float, text: str, user: str = "") -> None:
        """Count one chat message, unless it is a bot, a command or a notice."""
        # Bot messages and "!commands" say nothing about the stream.
        if user.lower() in BOTS or text.startswith("!"):
            return
        sec = int(ts)
        norm = normalize_chat(text)
        if _NOISE.search(norm):
            return
        self.count[sec] += 1
        if is_reaction(norm):
            self.reactions[sec] += 1
        weight = sum(self.single.get(word, 0.0) for word in set(norm.split()))
        weight += sum(v for k, v in self.multi.items() if k in norm)
        self.hype[sec] += weight
        if len(self.texts[sec]) < 60:
            self.texts[sec].append(norm)

    def raw(self, sec: int) -> float:
        """Activity for one second: rate, boosted by hype words and by how
        many people typed the same thing in the last 3 seconds."""
        count = self.count.get(sec, 0)
        if count == 0:
            return 0.0
        hype_norm = min(self.hype.get(sec, 0.0) / count, 3.0)
        recent = [t for s in range(sec - 2, sec + 1) for t in self.texts.get(s, []) if t]
        uniformity = 0.0
        if len(recent) >= 5:
            uniformity = Counter(recent).most_common(1)[0][1] / len(recent)
        return count * (1.0 + hype_norm + uniformity)

    def reaction_share(self, sec: int, window: int = 6) -> float:
        """Share of messages in the last `window` seconds that are reactions.
        A real moment fills chat with laughter or shock. A raid or a sub
        train fills it with something else."""
        total = sum(self.count.get(s, 0) for s in range(sec - window + 1, sec + 1))
        if total < 5:
            return 0.0
        return sum(self.reactions.get(s, 0) for s in range(sec - window + 1, sec + 1)) / total

    def timeline(self, start: float, end: float, origin: float, limit: int = 60) -> list[str]:
        """Messages in a time range as "[seconds] text" lines on the same
        timeline as the transcript, for the ranking prompt."""
        out: list[str] = []
        for sec in range(int(start), int(end) + 1):
            for text in self.texts.get(sec, []):
                out.append(f"[{sec - origin:.0f}] {text}")
        if len(out) > limit:
            step = len(out) / limit
            out = [out[int(i * step)] for i in range(limit)]
        return out

    def sample(self, start: float, end: float, limit: int = 40) -> list[str]:
        """Some messages from a time range, for the ranking prompt."""
        out: list[str] = []
        for sec in range(int(start), int(end) + 1):
            out.extend(self.texts.get(sec, []))
        if len(out) > limit:
            step = len(out) / limit
            out = [out[int(i * step)] for i in range(limit)]
        return out

    def prune(self, before_sec: int) -> None:
        """Forget seconds that are too old to matter."""
        for store in (self.count, self.hype, self.texts, self.reactions):
            for key in [k for k in store if k < before_sec]:
                del store[key]


def fuse(chat_z: float, audio_z: float, motion_z: float, weights: dict[str, float],
         recent_chat_max: float = 0.0, recent_audio_max: float = 0.0) -> float:
    """Combine the three z-scores into one hype value.

    Negative z-scores are clipped to zero so a quiet chat cannot cancel a loud
    scream. When chat and the streamer's audio both spike within a few seconds
    the score gets a 1.3x bonus: that pairing is the best sign of a real moment.
    """
    score = (weights.get("chat", 0.5) * max(chat_z, 0.0)
             + weights.get("audio", 0.3) * max(audio_z, 0.0)
             + weights.get("motion", 0.2) * max(motion_z, 0.0))
    if max(chat_z, recent_chat_max) > 2.0 and max(audio_z, recent_audio_max) > 2.0:
        score *= 1.3
    return score


class SignalEngine:
    """Holds the per-second signals for one stream and computes hype on demand.

    Seconds are integers on whatever clock the caller uses: wall-clock seconds
    for a live stream, seconds from the start for a VOD.
    """

    def __init__(self, hype_tokens: dict[str, float], weights: dict[str, float],
                 baseline_window_s: int = 300, has_chat: bool = True):
        self.chat = ChatSignal(hype_tokens)
        self.audio: dict[int, float] = {}
        self.motion: dict[int, float] = {}
        self.weights = weights
        self.window = baseline_window_s
        self.has_chat = has_chat
        self.start_sec: int | None = None
        self._z: dict[int, tuple[float, float, float]] = {}
        self.hype_history: dict[int, float] = {}

    def add_chat(self, ts: float, text: str, user: str = "") -> None:
        """One chat message."""
        self._mark_start(int(ts))
        self.chat.add(ts, text, user)

    def add_audio(self, start_sec: int, values: np.ndarray) -> None:
        """Loudness, one value per second."""
        self._mark_start(start_sec)
        for i, v in enumerate(values):
            self.audio[start_sec + i] = float(v)

    def add_motion(self, start_sec: int, values: np.ndarray) -> None:
        """Picture change, one value per second."""
        self._mark_start(start_sec)
        for i, v in enumerate(values):
            self.motion[start_sec + i] = float(v)

    def _mark_start(self, sec: int) -> None:
        """Remember the first second there is any data for."""
        if self.start_sec is None or sec < self.start_sec:
            self.start_sec = sec

    def _history(self, getter, sec: int) -> np.ndarray:
        """The values of the last few minutes, which say what is normal for this stream."""
        # `is None` matters: a VOD's timeline starts at second 0, which is falsy.
        lo = max(sec - self.window, sec if self.start_sec is None else self.start_sec)
        return np.array([getter(s) for s in range(lo, sec)], dtype=np.float64)

    def z_scores(self, sec: int) -> tuple[float, float, float]:
        """(chat_z, audio_z, motion_z) for one second."""
        if sec in self._z:
            return self._z[sec]
        chat_z = 0.0
        if self.has_chat:
            chat_z = robust_z(self._history(self.chat.raw, sec), self.chat.raw(sec), floor=1.0)
        audio_z = 0.0
        if sec in self.audio:
            hist = np.array([self.audio[s] for s in range(sec - self.window, sec) if s in self.audio])
            audio_z = robust_z(hist, self.audio[sec], floor=1.5)
        motion_z = 0.0
        if sec in self.motion:
            hist = np.array([self.motion[s] for s in range(sec - self.window, sec) if s in self.motion])
            motion_z = robust_z(hist, self.motion[sec], floor=0.5)
        self._z[sec] = (chat_z, audio_z, motion_z)
        return self._z[sec]

    def hype(self, sec: int) -> float:
        """How unusual this second is: chat, sound and movement in one number."""
        chat_z, audio_z, motion_z = self.z_scores(sec)
        recent = [self.z_scores(s) for s in range(sec - 5, sec)]
        weights = self.weights
        if not self.has_chat:
            # With no chat feed, spread chat's weight over audio and motion.
            weights = {"chat": 0.0, "audio": 0.6, "motion": 0.4}
        value = fuse(chat_z, audio_z, motion_z, weights,
                     max((r[0] for r in recent), default=0.0),
                     max((r[1] for r in recent), default=0.0))
        self.hype_history[sec] = value
        return value

    def sustained(self, sec: int, seconds: int) -> tuple[float, float, float]:
        """(chat, audio, motion) for the reaction ending at `sec`. Chat and
        audio are averaged over the last few seconds, so a laugh that lasts
        beats a door slam. Motion takes the highest second: a cut is instant."""
        z = [self.z_scores(s) for s in range(sec - seconds + 1, sec + 1)]
        return (sum(max(v[0], 0.0) for v in z) / seconds, sum(max(v[1], 0.0) for v in z) / seconds,
                max(v[2] for v in z))

    def prune(self, before_sec: int) -> None:
        """Drop data older than the baseline needs, to bound memory."""
        self.chat.prune(before_sec)
        for store in (self.audio, self.motion, self._z, self.hype_history):
            for key in [k for k in store if k < before_sec]:
                del store[key]
