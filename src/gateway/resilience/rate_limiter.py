from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any

_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])

local data = redis.call("HMGET", key, "tokens", "last_refill")
local tokens = tonumber(data[1])
local last_refill = tonumber(data[2])

if tokens == nil then
    tokens = capacity
    last_refill = now
else
    local elapsed = math.max(0, now - last_refill)
    tokens = math.min(capacity, tokens + elapsed * refill_rate)
    last_refill = now
end

local allowed = 0
local retry_after = 0
if tokens >= requested then
    tokens = tokens - requested
    allowed = 1
else
    retry_after = (requested - tokens) / refill_rate
end

redis.call("HSET", key, "tokens", tostring(tokens), "last_refill", tostring(last_refill))
redis.call("EXPIRE", key, math.ceil(capacity / refill_rate * 2) + 1)

return {allowed, tostring(tokens), tostring(retry_after)}
"""


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    remaining_tokens: float
    retry_after_sec: float
    limit_capacity: int


class DistributedTokenBucketLimiter:
    """Atomic Redis Lua token bucket limiter with automatic in-memory fallback."""

    def __init__(
        self,
        redis_client: Any | None,
        capacity: int = 60,
        refill_per_sec: float = 10.0,
        key_prefix: str = "gw:rl",
    ) -> None:
        self._redis = redis_client
        self._capacity = capacity
        self._refill_per_sec = refill_per_sec
        self._key_prefix = key_prefix
        self._script = redis_client.register_script(_TOKEN_BUCKET_LUA) if redis_client else None
        self._lua_broken = False
        self._local_lock = asyncio.Lock()
        self._local_buckets: dict[str, tuple[float, float]] = {}

    async def check_and_consume(
        self,
        tenant_id: str,
        tokens_requested: float = 1.0,
    ) -> RateLimitDecision:
        """Attempt to consume `tokens_requested` from tenant's token bucket."""
        now = time.time()
        if self._script is not None and not self._lua_broken:
            try:
                key = f"{self._key_prefix}:{tenant_id}"
                res = await self._script(
                    keys=[key],
                    args=[self._capacity, self._refill_per_sec, now, tokens_requested],
                )
                return RateLimitDecision(
                    allowed=bool(int(res[0])),
                    remaining_tokens=float(res[1]),
                    retry_after_sec=float(res[2]),
                    limit_capacity=self._capacity,
                )
            except Exception:
                # Fallback gracefully if Redis Lua runtime is unavailable (e.g., fakeredis without lupa)
                self._lua_broken = True

        async with self._local_lock:
            tokens, last_refill = self._local_buckets.get(
                tenant_id, (float(self._capacity), now)
            )
            elapsed = max(0.0, now - last_refill)
            tokens = min(float(self._capacity), tokens + elapsed * self._refill_per_sec)
            if tokens >= tokens_requested:
                tokens -= tokens_requested
                self._local_buckets[tenant_id] = (tokens, now)
                return RateLimitDecision(
                    allowed=True,
                    remaining_tokens=tokens,
                    retry_after_sec=0.0,
                    limit_capacity=self._capacity,
                )
            retry_after = (tokens_requested - tokens) / self._refill_per_sec
            self._local_buckets[tenant_id] = (tokens, now)
            return RateLimitDecision(
                allowed=False,
                remaining_tokens=tokens,
                retry_after_sec=math.ceil(retry_after * 1000) / 1000.0,
                limit_capacity=self._capacity,
            )
