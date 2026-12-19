from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable


def compute_backoff_delay(
    attempt: int,
    base_delay_sec: float = 0.25,
    max_delay_sec: float = 4.0,
) -> float:
    """Calculate exponential backoff with full jitter to avoid thundering herds."""
    exp_cap = min(max_delay_sec, base_delay_sec * (2**attempt))
    return random.uniform(0.0, exp_cap)


async def retry_with_backoff[T](
    fn: Callable[[], Awaitable[T]],
    is_retryable: Callable[[Exception], bool],
    max_retries: int = 2,
    base_delay_sec: float = 0.2,
    max_delay_sec: float = 3.0,
) -> T:
    """Execute async callable with bounded retries and full-jitter exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not is_retryable(exc):
                raise
            delay = compute_backoff_delay(attempt, base_delay_sec, max_delay_sec)
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
