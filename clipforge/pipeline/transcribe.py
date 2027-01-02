"""Speech-to-text with word-level timestamps (faster-whisper).

The model is loaded once and kept in memory: loading takes several seconds,
and the 2-minute target has no room to pay that on every clip.
"""
from __future__ import annotations

import os
import site
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import get_config
from ..util import ffmpeg as ff
from ..util.log import get_logger

log = get_logger("pipeline.transcribe")


@dataclass
class Word:
    """One spoken word, when it was said and how sure Whisper is."""

    w: str
    start: float
    end: float
    prob: float = 1.0


@dataclass
class Transcript:
    """All words of a piece of footage."""

    words: list[Word] = field(default_factory=list)
    language: str = "en"

    def text(self) -> str:
        """The words as one text."""
        return " ".join(w.w for w in self.words)

    def to_json(self) -> list[dict]:
        """The words as they are saved in the database."""
        return [{"w": w.w, "start": round(w.start, 3), "end": round(w.end, 3), "prob": round(w.prob, 3)}
                for w in self.words]


_model = None
_model_name = ""
_load_lock = threading.Lock()
# One GPU job at a time on 8 GB cards; the larger profiles raise this.
_gpu_slots: threading.Semaphore | None = None


def add_nvidia_dll_dirs() -> list[str]:
    """Make the NVIDIA libraries installed by pip findable on Windows.

    GPU transcription needs cuBLAS and cuDNN. The pip packages
    nvidia-cublas-cu12 and nvidia-cudnn-cu12 put their DLLs under
    site-packages/nvidia/*/bin, which Windows does not search by itself.
    """
    if sys.platform != "win32":
        return []
    roots = list(site.getsitepackages())
    try:
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    added: list[str] = []
    for root in roots:
        for folder in Path(root).glob("nvidia/*/bin"):
            if str(folder) not in added:
                added.append(str(folder))
                try:
                    os.add_dll_directory(str(folder))
                except OSError:
                    pass
    if added:
        os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + os.environ.get("PATH", "")
    return added


def _load_model(force_cpu: bool = False):
    """Load the model for the active hardware profile, falling back to a
    smaller GPU model and then to CPU if the first choice does not fit."""
    global _model, _model_name, _gpu_slots
    with _load_lock:
        if _model is not None and not force_cpu:
            return _model
        add_nvidia_dll_dirs()
        from faster_whisper import WhisperModel  # imported late: optional dependency

        cfg = get_config().settings
        _gpu_slots = threading.Semaphore(max(1, cfg.workers.gpu_transcribe_workers))
        attempts = []
        if cfg.hardware_profile != "cpu" and not force_cpu:
            attempts += [(cfg.transcribe.model_gpu, "cuda", cfg.transcribe.compute_type_gpu),
                         (cfg.transcribe.fallback_model_gpu, "cuda", "int8_float16")]
        attempts.append((cfg.transcribe.model_cpu, "cpu", "int8"))
        for name, device, compute in attempts:
            try:
                _model = WhisperModel(name, device=device, compute_type=compute)
                _model_name = f"{name} on {device} ({compute})"
                log.info("loaded whisper model %s", _model_name)
                return _model
            except Exception as exc:
                log.warning("could not load %s on %s: %s", name, device, exc)
        raise RuntimeError("no whisper model could be loaded")


def model_description() -> str:
    """Which model is loaded, for the log."""
    return _model_name or "not loaded"


def decode_audio(path: Path) -> np.ndarray:
    """Decode any media file to 16 kHz mono float32 with the ffmpeg program.

    faster-whisper can decode files itself through the PyAV library, but its
    release and PyAV's release do not always agree (a real crash on first
    run), so the audio is decoded here and handed over as an array.
    """
    raw = ff.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn",
                  "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], timeout=120).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def spread_words(lines: list[Word]) -> list[Word]:
    """Whole lines as single words, their time shared evenly."""
    out = []
    for line in lines:
        parts = line.w.split()
        step = (line.end - line.start) / max(1, len(parts))
        out += [Word(w, line.start + i * step, line.start + (i + 1) * step) for i, w in enumerate(parts)]
    return out


# Clip jobs come first on the GPU. The live transcriber (which listens to
# every segment of every stream) waits while any clip job wants the GPU.
_clip_waiting = 0
_waiting_lock = threading.Lock()


def clip_jobs_waiting() -> int:
    """How many clips wait for the GPU. Live listening makes room for them."""
    return _clip_waiting


def on_cpu() -> bool:
    """Did it fall back to the processor?"""
    return "on cpu" in _model_name


def transcribe(audio_path: Path, _retry_on_cpu: bool = True) -> Transcript:
    """Transcribe a short clip. Returns an empty transcript (no captions) when
    faster-whisper is not installed, so the rest of the pipeline still runs."""
    try:
        audio = decode_audio(audio_path)
    except Exception as exc:
        log.error("could not decode audio of %s: %s", audio_path.name, exc)
        return Transcript()
    return transcribe_audio(audio, _retry_on_cpu=_retry_on_cpu)


def transcribe_audio(audio: np.ndarray, *, low_priority: bool = False, _retry_on_cpu: bool = True,
                     word_timestamps: bool = True) -> Transcript:
    """Transcribe 16 kHz mono audio. `low_priority` jobs (the live
    transcriber) wait until no clip job is waiting for the GPU."""
    global _clip_waiting
    try:
        model = _load_model()
    except ImportError:
        log.warning("faster-whisper is not installed; clips will have no captions")
        return Transcript()
    except RuntimeError as exc:
        log.error("%s", exc)
        return Transcript()

    language = get_config().settings.transcribe.language
    assert _gpu_slots is not None
    if len(audio) < 1600:
        return Transcript()
    if low_priority:
        while _clip_waiting > 0:
            time.sleep(0.2)
    else:
        with _waiting_lock:
            _clip_waiting += 1
    try:
        with _gpu_slots:
            if not low_priority:
                with _waiting_lock:
                    _clip_waiting -= 1
                low_priority = True       # counted down once
            segments, info = model.transcribe(
                audio, word_timestamps=word_timestamps, vad_filter=True,
                language=None if language == "auto" else language, beam_size=1,
            )
            words: list[Word] = []
            for segment in segments:
                if word_timestamps:
                    for word in segment.words or []:
                        text = word.word.strip()
                        if text:
                            words.append(Word(text, float(word.start), float(word.end), float(word.probability)))
                else:
                    words.append(Word(segment.text.strip(), float(segment.start), float(segment.end)))
    except Exception as exc:
        if word_timestamps and isinstance(exc, IndexError):
            # faster-whisper crashes when a line gets no word times back. Take
            # whole lines and spread their words evenly: good enough to judge by.
            log.warning("no word times for this audio (%s); using line times", exc)
            t = transcribe_audio(audio, low_priority=low_priority, _retry_on_cpu=_retry_on_cpu, word_timestamps=False)
            return Transcript(spread_words(t.words), t.language)
        if _retry_on_cpu and any(k in str(exc).lower() for k in ("cublas", "cudnn", "cuda", "cannot be loaded")):
            # The GPU libraries are missing. Captions on the CPU are slower
            # and a little less accurate, but far better than none.
            log.error("GPU transcription failed (%s). Switching to the CPU model. To fix: "
                      'pip install -e ".[transcribe]" then restart.', exc)
            try:
                _load_model(force_cpu=True)
                return transcribe_audio(audio, _retry_on_cpu=False, word_timestamps=word_timestamps)
            except Exception as cpu_exc:
                exc = cpu_exc
        # A clip without captions beats no clip at all.
        log.error("transcription failed (%s); this clip will have no captions", exc)
        return Transcript()
    finally:
        if not low_priority:      # failed before reaching the GPU
            with _waiting_lock:
                _clip_waiting -= 1
    return Transcript(words=words, language=getattr(info, "language", "en"))
