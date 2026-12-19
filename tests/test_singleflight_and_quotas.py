from __future__ import annotations

import asyncio
from pathlib import Path

import fakeredis.aioredis
import httpx
import pytest

from gateway.config import Settings
from gateway.main import create_app
from gateway.resilience.quota_manager import TenantBudgetAndTPMLimiter


@pytest.mark.asyncio
async def test_singleflight_coalesces_concurrent_misses(gateway_client: httpx.AsyncClient) -> None:
    payload = {
        "model": "auto",
        "messages": [
            {"role": "user", "content": "Explain consistent hashing virtual nodes distribution math"}
        ],
        "temperature": 0.1,
    }
    responses = await asyncio.gather(
        *(
            gateway_client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-Tenant-ID": f"sf-user-{i}"},
            )
            for i in range(12)
        )
    )
    assert all(r.status_code == 200 for r in responses)
    coalesced_count = sum(1 for r in responses if r.headers["X-Gateway-Coalesced"] == "true")
    leader_count = sum(1 for r in responses if r.headers["X-Gateway-Coalesced"] == "false")
    assert leader_count == 1
    assert coalesced_count == 11


@pytest.mark.asyncio
async def test_streaming_singleflight_coalescing(gateway_client: httpx.AsyncClient) -> None:
    payload = {
        "model": "auto",
        "messages": [
            {"role": "user", "content": "Explain PostgreSQL transactional outbox pattern cleanly"}
        ],
        "temperature": 0.1,
        "stream": True,
    }

    async def read_stream(idx: int) -> tuple[str, str]:
        async with gateway_client.stream(
            "POST",
            "/v1/chat/completions",
            json=payload,
            headers={"X-Tenant-ID": f"stream-u-{idx}"},
        ) as resp:
            assert resp.status_code == 200
            lines = [line async for line in resp.aiter_lines() if line.startswith("data:")]
            return resp.headers["X-Gateway-Coalesced"], lines[-1]

    results = await asyncio.gather(*(read_stream(i) for i in range(5)))
    assert all(last == "data: [DONE]" for _, last in results)
    assert sum(1 for c, _ in results if c == "true") >= 1


@pytest.mark.asyncio
async def test_tpm_and_daily_budget_reservation_and_reconciliation(
    mock_llm_url: str,
    tmp_path: Path,
) -> None:
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    limiter = TenantBudgetAndTPMLimiter(
        redis_client=fake_redis, tpm_limit=1000, daily_usd_budget=0.002
    )
    r1 = await limiter.reserve("t1", estimated_tokens=600, estimated_max_usd=0.001)
    assert r1.allowed is True

    # Exceeds TPM (400 left < 500 requested)
    r2 = await limiter.reserve("t1", estimated_tokens=500, estimated_max_usd=0.0005)
    assert r2.allowed is False
    assert r2.reason == "tpm_limit_exceeded"

    # Reconcile r1 back (0 actual tokens/cost) -> frees budget
    await limiter.reconcile(
        "t1", reserved_tokens=600, actual_tokens=0, reserved_usd=0.001, actual_usd=0.0
    )
    info = await limiter.inspect("t1")
    assert info["tpm_remaining"] >= 999.0
    assert info["daily_usd_spent"] == 0.0

    # End-to-end daily budget 402 check via FastAPI
    settings = Settings(
        gateway_env="local",
        mock_llm_base_url=mock_llm_url,
        telemetry_db_url=f"sqlite+aiosqlite:///{(tmp_path / 'quota.db').as_posix()}",
        daily_usd_budget=0.00001,  # intentionally tiny to trigger budget exhaustion
        log_level="ERROR",
    )
    app = create_app(settings_override=settings, redis_override=fake_redis)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://qtest") as ac:
            resp = await ac.post(
                "/v1/chat/completions",
                json={"model": "auto", "messages": [{"role": "user", "content": "Hello"}]},
                headers={"X-Tenant-ID": "poor-tenant"},
            )
            assert resp.status_code == 402
    await fake_redis.aclose()
