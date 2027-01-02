"""Retry with exponential backoff for network calls.

Every external call goes through this so one flaky API never stops the system.
"""
from __future__ import annotations

import asyncio
import random
from typing import Awaitable, Callable, TypeVar

from .log import get_logger

T = TypeVar("T")
log = get_logger("util.retry")


async def with_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    what: str,
    tries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
) -> T:
    """Call `fn` until it works, waiting longer after each failure. Raises the last error when it never does."""
    last_exc: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            return await fn()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt == tries:
                break
            # Jitter keeps many channels from retrying at the same instant.
            delay = min(max_delay, base_delay * 2 ** (attempt - 1)) * (0.7 + random.random() * 0.6)
            log.warning("%s failed (try %d/%d): %s; retrying in %.1fs", what, attempt, tries, exc, delay)
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
