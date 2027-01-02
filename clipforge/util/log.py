"""Logging setup: readable console output plus a rotating file.

Uses the standard library instead of structlog to keep dependencies small.
Every component logs through `get_logger(name)` so lines carry their source.
"""
from __future__ import annotations

import atexit
import logging
import queue
import sys
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path

_configured = False


def setup_logging(log_dir: Path | None = None, level: int = logging.INFO) -> None:
    """Send the log to the screen and to data/logs. Written from its own thread, so a slow screen
    cannot stop the app."""
    global _configured
    if _configured:
        return
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)-24s %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(level)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    handlers: list[logging.Handler] = [console]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "clipforge.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        handlers.append(file_handler)
    # Log lines go onto a queue and a background thread writes them out.
    # Why: writing to the Windows console can block for minutes (for example
    # while text is selected in the window). Written directly, that froze the
    # whole program; through a queue only the log output waits.
    log_queue: queue.Queue = queue.Queue(-1)
    root.addHandler(QueueHandler(log_queue))
    listener = QueueListener(log_queue, *handlers)
    listener.start()
    atexit.register(listener.stop)
    # These libraries are noisy at INFO.
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "discord", "websockets", "openai",
                  "huggingface_hub", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """The logger for one file. Its name is that file's place, so a log line tagged
    "posting.queue" comes from clipforge/posting/queue.py."""
    return logging.getLogger(name)


def disable_console_quick_edit() -> None:
    """Turn off "QuickEdit" for this console window on Windows.

    With QuickEdit on, clicking or selecting text in the window pauses
    everything the program prints until Enter is pressed. To copy log text,
    open data/logs/clipforge.log instead.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            ENABLE_QUICK_EDIT, ENABLE_EXTENDED_FLAGS = 0x0040, 0x0080
            kernel32.SetConsoleMode(handle, (mode.value & ~ENABLE_QUICK_EDIT) | ENABLE_EXTENDED_FLAGS)
    except Exception:
        pass
