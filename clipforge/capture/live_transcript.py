"""Listens to every live stream: transcribes each finished segment so the
detector knows what the streamer is saying, in near real time.

Why: chat speed says little about whether something is entertaining. The
streamer's own reaction does. "Clip that", "no way", "bro what", screaming
and laughing are the best cheap evidence that a moment is worth a look, and
the last two minutes of speech give the AI editor the context a clip needs.

The same whisper model as the clip pipeline runs on the GPU at low priority:
it waits whenever a clip job wants the GPU, and if it falls behind it drops
old segments instead of building a backlog. On a CPU-only machine it turns
itself off (too slow to keep up).
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..config import _load_yaml
from ..pipeline import transcribe as tr
from ..pipeline.transcribe import Word
from ..util.log import get_logger

log = get_logger("capture.live_transcript")

DEFAULT_CUES = {
    "clip_requests": ["clip that", "clip it", "clip this", "somebody clip", "chat clip", "clip clip",
                      "someone clip", "clip the last", "that's a clip", "thats a clip"],
    "reactions": ["no way", "bro what", "what the", "oh my god", "oh my gosh", "are you serious", "i'm crying",
                  "im crying", "i'm dead", "im dead", "what just happened", "did you see that", "let's go",
                  "lets go", "holy", "haha", "hahaha", "are you kidding", "no no no", "oh no", "yo what",
                  "what was that", "bro", "wait what", "i can't", "i cant", "dude", "nah"],
}
# Words that may surround a cue without turning it into an ordinary sentence.
_FILLER = set("bro yo oh man dude chat guys wait what no nah okay ok yeah my god hey holy".split())
_ASKING = _FILLER | set("can could you someone somebody please right now for me us that this it".split())
_PAUSE_S = 0.6
_STOP = re.compile(r"[.!?,…]+[\"'”’]*$")
_NORM = re.compile(r"[^a-z0-9' ]+")


def load_cues() -> dict[str, list[str]]:
    """The phrases to listen for, from config/speech_cues.yaml."""
    data = _load_yaml("speech_cues.yaml", DEFAULT_CUES)
    return {k: [str(p).lower() for p in data.get(k, DEFAULT_CUES[k])] for k in DEFAULT_CUES}


def _norm(text: str) -> str:
    """Lower case, without punctuation, so "Clip that!" matches "clip that"."""
    return _NORM.sub(" ", text.lower().replace("’", "'")).strip()


@dataclass
class Cue:
    """One phrase the streamer said that hints at a moment."""

    ts: float          # wall-clock seconds
    kind: str          # "clip_request" | "reaction"
    phrase: str


class RollingTranscript:
    """What a streamer said, on the wall clock, for the last ~20 minutes."""

    def __init__(self, cues: dict[str, list[str]] | None = None):
        self.words: list[Word] = []
        self.cues = cues or load_cues()
        # Short words only count as a reaction when said alone ("bro" in the
        # middle of a sentence is just how people talk).
        self._solo_only = {"bro", "dude", "nah", "holy", "yo"} & set(self.cues["reactions"])

    def add(self, wall_start: float, words: list[Word]) -> None:
        """Add a segment's words, moved from segment time to real time."""
        for w in words:
            self.words.append(Word(w.w, wall_start + w.start, wall_start + w.end, w.prob))
        self.words.sort(key=lambda w: w.start)

    def between(self, t0: float, t1: float) -> list[Word]:
        """The words spoken between two times."""
        return [w for w in self.words if w.end > t0 and w.start < t1]

    def lines(self, t0: float, t1: float, origin: float, gap: float = 1.2) -> list[str]:
        """Speech as short lines, each tagged with its time relative to
        `origin` (negative = before the footage starts)."""
        out, current, start = [], [], None
        prev_end = None
        for w in self.between(t0, t1):
            if current and (w.start - prev_end > gap or len(current) >= 18):
                out.append(f"[{start - origin:+.0f}s] {' '.join(current)}")
                current = []
            if not current:
                start = w.start
            current.append(w.w)
            prev_end = w.end
        if current:
            out.append(f"[{start - origin:+.0f}s] {' '.join(current)}")
        return out

    @staticmethod
    def _utterance(words: list[Word], i: int, end: int, *, punctuation: bool) -> tuple[int, int]:
        """The stretch of speech around words[i:end], up to the nearest pause
        (or punctuation mark) on each side."""
        def breaks(k: int) -> bool:         # between word k and word k + 1
            return (words[k + 1].start - words[k].end >= _PAUSE_S
                    or punctuation and bool(_STOP.search(words[k].w.strip())))
        while i > 0 and not breaks(i - 1):
            i -= 1
        while end < len(words) and not breaks(end - 1):
            end += 1
        return i, end

    def find_cues(self, t0: float, t1: float) -> list[Cue]:
        """Cues said as a short reaction of their own. The same words inside a
        sentence ("what the guy said was") are just talking."""
        # Look a little wider, or a sentence cut by the window would look short.
        words = self.between(t0 - 5, t1 + 5)
        tokens = [_norm(w.w) for w in words]
        found: list[Cue] = []
        for kind, phrases in (("clip_request", self.cues["clip_requests"]), ("reaction", self.cues["reactions"])):
            for phrase in phrases:
                parts = phrase.split()
                n = len(parts)
                for i in range(len(tokens) - n + 1):
                    if [t.strip("'") for t in tokens[i:i + n]] != [p.strip("'") for p in parts]:
                        continue
                    if words[i + n - 1].end <= t0 or words[i].start >= t1:
                        continue
                    # "Bro, listen" is how people talk, so a comma does not set these words apart.
                    solo = kind == "reaction" and phrase in self._solo_only
                    a, b = self._utterance(words, i, i + n, punctuation=not solo)
                    allowed = set(parts) | (set() if solo else _ASKING if kind == "clip_request" else _FILLER)
                    if not set(tokens[a:b]) <= allowed:
                        continue
                    found.append(Cue(words[i].start, kind, phrase))
        found.sort(key=lambda c: c.ts)
        return found

    def prune(self, before: float) -> None:
        """Forget old words, so a long stream does not fill the memory."""
        self.words = [w for w in self.words if w.end >= before]


@dataclass
class _Job:
    """One recorded segment waiting to be listened to."""

    key: str
    path: Path
    wall_start: float
    done: Callable[[float, list[Word]], None]


class LiveTranscriber:
    """One worker for all streams, so the GPU never runs two live jobs at once."""

    MAX_BACKLOG_PER_STREAM = 2

    def __init__(self) -> None:
        self.queue: list[_Job] = []
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.enabled = True
        self.done_count = 0
        self.dropped = 0

    def submit(self, key: str, path: Path, wall_start: float, done: Callable[[float, list[Word]], None]) -> None:
        """Put a finished segment in line. `done` gets its words later."""
        if not self.enabled:
            return
        mine = [j for j in self.queue if j.key == key]
        while len(mine) >= self.MAX_BACKLOG_PER_STREAM:
            # Behind: drop this stream's oldest segment. Fresh speech matters more.
            self.queue.remove(mine.pop(0))
            self.dropped += 1
        self.queue.append(_Job(key, path, wall_start, done))
        self._wake.set()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="live-transcriber")

    async def _run(self) -> None:
        """Work through the line for ever, one segment at a time."""
        while True:
            if not self.queue:
                self._wake.clear()
                await self._wake.wait()
                continue
            job = self.queue.pop(0)
            try:
                words = await asyncio.to_thread(self._transcribe, job.path)
                if words is not None:
                    job.done(job.wall_start, words)
                    self.done_count += 1
            except Exception as exc:
                log.debug("live transcription of %s failed: %s", job.path.name, exc)
            if tr.on_cpu() and self.enabled:
                self.enabled = False
                self.queue.clear()
                log.warning("whisper is running on the CPU; live listening is off (it would fall behind)")

    @staticmethod
    def _transcribe(path: Path) -> list[Word] | None:
        """The words in one segment, or None when its file is already gone."""
        if not path.exists():
            return None
        audio = tr.decode_audio(path)
        return tr.transcribe_audio(audio, low_priority=True).words


_shared: LiveTranscriber | None = None


def shared() -> LiveTranscriber:
    """The one listener all streams use, because there is one GPU."""
    global _shared
    if _shared is None:
        _shared = LiveTranscriber()
    return _shared
