from __future__ import annotations

import asyncio

import fakeredis.aioredis
import pytest

from gateway.resilience.rate_limiter import DistributedTokenBucketLimiter


@pytest.mark.asyncio
async def test_token_bucket_burst_exhaustion_and_refill() -> None:
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    limiter = DistributedTokenBucketLimiter(
        redis_client=fake_redis,
        capacity=3,
        refill_per_sec=10.0,
    )

    # Burst of 3 succeeds
    for _ in range(3):
        d = await limiter.check_and_consume("tenant-a")
        assert d.allowed is True

    # 4th immediately denied
    denied = await limiter.check_and_consume("tenant-a")
    assert denied.allowed is False
    assert denied.retry_after_sec > 0.0

    # Independent tenant unaffected
    other = await limiter.check_and_consume("tenant-b")
    assert other.allowed is True

    # Wait 0.15s for ~1.5 tokens to refill
    await asyncio.sleep(0.15)
    refilled = await limiter.check_and_consume("tenant-a")
    assert refilled.allowed is True
    await fake_redis.aclose()
