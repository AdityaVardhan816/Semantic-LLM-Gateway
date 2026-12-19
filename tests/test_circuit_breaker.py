from __future__ import annotations

import asyncio

import pytest

from gateway.resilience.circuit_breaker import CircuitBreaker, CircuitState


@pytest.mark.asyncio
async def test_circuit_breaker_lifecycle() -> None:
    cb = CircuitBreaker(
        provider_name="test_prov",
        failure_threshold=2,
        recovery_timeout_sec=0.15,
    )
    assert cb.state == CircuitState.CLOSED
    assert await cb.allow_request() is True

    # Two failures open the circuit
    await cb.record_failure()
    assert cb.state == CircuitState.CLOSED
    await cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert await cb.allow_request() is False

    # After recovery timeout, enters HALF_OPEN and allows one probe
    await asyncio.sleep(0.18)
    assert await cb.allow_request() is True
    assert cb.state == CircuitState.HALF_OPEN
    assert await cb.allow_request() is False

    # Success closes circuit again
    await cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert await cb.allow_request() is True
