from __future__ import annotations

import asyncio
import time
from enum import IntEnum

from gateway.metrics import CIRCUIT_BREAKER_STATE


class CircuitState(IntEnum):
    CLOSED = 0
    HALF_OPEN = 1
    OPEN = 2


class CircuitBreakerOpenError(RuntimeError):
    """Raised when attempting to call a provider whose circuit is OPEN."""

    def __init__(self, provider: str, retry_after_sec: float) -> None:
        self.provider = provider
        self.retry_after_sec = retry_after_sec
        super().__init__(
            f"Circuit breaker OPEN for provider '{provider}' (retry in {retry_after_sec:.1f}s)"
        )


class CircuitBreaker:
    """Async per-provider CLOSED -> OPEN -> HALF_OPEN state machine."""

    def __init__(
        self,
        provider_name: str,
        failure_threshold: int = 5,
        recovery_timeout_sec: float = 15.0,
        half_open_max_calls: int = 1,
    ) -> None:
        self.provider_name = provider_name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_sec = recovery_timeout_sec
        self.half_open_max_calls = half_open_max_calls

        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float = 0.0
        self._half_open_inflight = 0
        self._lock = asyncio.Lock()
        CIRCUIT_BREAKER_STATE.labels(provider=provider_name).set(int(self._state))

    @property
    def state(self) -> CircuitState:
        return self._state

    def _set_state(self, new_state: CircuitState) -> None:
        self._state = new_state
        CIRCUIT_BREAKER_STATE.labels(provider=self.provider_name).set(int(new_state))

    async def allow_request(self) -> bool:
        """Check whether an upstream request is permitted right now."""
        async with self._lock:
            now = time.monotonic()
            if self._state == CircuitState.CLOSED:
                return True

            if self._state == CircuitState.OPEN:
                elapsed = now - self._opened_at
                if elapsed >= self.recovery_timeout_sec:
                    self._set_state(CircuitState.HALF_OPEN)
                    self._half_open_inflight = 1
                    return True
                return False

            # HALF_OPEN: permit limited probe calls
            if self._half_open_inflight < self.half_open_max_calls:
                self._half_open_inflight += 1
                return True
            return False

    async def record_success(self) -> None:
        async with self._lock:
            self._consecutive_failures = 0
            self._half_open_inflight = 0
            if self._state != CircuitState.CLOSED:
                self._set_state(CircuitState.CLOSED)

    async def record_failure(self) -> None:
        async with self._lock:
            self._consecutive_failures += 1
            if self._state == CircuitState.HALF_OPEN:
                self._half_open_inflight = 0
                self._opened_at = time.monotonic()
                self._set_state(CircuitState.OPEN)
            elif (
                self._state == CircuitState.CLOSED
                and self._consecutive_failures >= self.failure_threshold
            ):
                self._opened_at = time.monotonic()
                self._set_state(CircuitState.OPEN)

    def remaining_open_seconds(self) -> float:
        if self._state != CircuitState.OPEN:
            return 0.0
        return max(0.0, self.recovery_timeout_sec - (time.monotonic() - self._opened_at))
