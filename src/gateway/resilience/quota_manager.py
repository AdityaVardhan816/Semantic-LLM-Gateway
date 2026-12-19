from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

# Atomic Redis Lua script reserving TPM tokens & daily USD budget pre-flight
_RESERVE_QUOTA_LUA = """
local tpm_key = KEYS[1]
local usd_key = KEYS[2]
local tpm_limit = tonumber(ARGV[1])
local usd_limit = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local est_tokens = tonumber(ARGV[4])
local est_usd = tonumber(ARGV[5])
local day_ttl = tonumber(ARGV[6])

-- Refill TPM bucket (rate = tpm_limit / 60 per sec)
local tpm_data = redis.call("HMGET", tpm_key, "tokens", "last_refill")
local avail_tokens = tonumber(tpm_data[1])
local last_refill = tonumber(tpm_data[2])
local refill_per_sec = tpm_limit / 60.0

if avail_tokens == nil then
    avail_tokens = tpm_limit
    last_refill = now
else
    local elapsed = math.max(0, now - last_refill)
    avail_tokens = math.min(tpm_limit, avail_tokens + elapsed * refill_per_sec)
    last_refill = now
end

local spent_usd = tonumber(redis.call("GET", usd_key) or "0")

if avail_tokens < est_tokens then
    local deficit = est_tokens - avail_tokens
    local retry_after = deficit / refill_per_sec
    redis.call("HSET", tpm_key, "tokens", tostring(avail_tokens), "last_refill", tostring(last_refill))
    redis.call("EXPIRE", tpm_key, 120)
    return {0, "tpm_limit_exceeded", tostring(avail_tokens), tostring(spent_usd), tostring(retry_after)}
end

if (spent_usd + est_usd) > usd_limit then
    return {0, "daily_budget_exceeded", tostring(avail_tokens), tostring(spent_usd), "60"}
end

avail_tokens = avail_tokens - est_tokens
spent_usd = spent_usd + est_usd

redis.call("HSET", tpm_key, "tokens", tostring(avail_tokens), "last_refill", tostring(last_refill))
redis.call("EXPIRE", tpm_key, 120)
redis.call("SET", usd_key, tostring(spent_usd), "EX", day_ttl)

return {1, "ok", tostring(avail_tokens), tostring(spent_usd), "0"}
"""

_RECONCILE_QUOTA_LUA = """
local tpm_key = KEYS[1]
local usd_key = KEYS[2]
local tpm_limit = tonumber(ARGV[1])
local token_delta = tonumber(ARGV[2]) -- reserved - actual (positive means refund)
local usd_delta = tonumber(ARGV[3])   -- reserved - actual (positive means refund)
local day_ttl = tonumber(ARGV[4])

local avail = tonumber(redis.call("HGET", tpm_key, "tokens"))
if avail ~= nil then
    local updated = math.max(0, math.min(tpm_limit, avail + token_delta))
    redis.call("HSET", tpm_key, "tokens", tostring(updated))
end

local spent = tonumber(redis.call("GET", usd_key) or "0")
local new_spent = math.max(0, spent - usd_delta)
redis.call("SET", usd_key, tostring(new_spent), "EX", day_ttl)
return {tostring(avail or tpm_limit), tostring(new_spent)}
"""


@dataclass(frozen=True)
class QuotaReservation:
    allowed: bool
    reason: str
    remaining_tpm_tokens: float
    daily_usd_spent: float
    daily_usd_limit: float
    retry_after_sec: float
    reserved_tokens: int
    reserved_usd: float


class QuotaExceededError(RuntimeError):
    def __init__(self, reservation: QuotaReservation) -> None:
        self.reservation = reservation
        super().__init__(
            f"Tenant quota exceeded ({reservation.reason}); retry after {reservation.retry_after_sec:.1f}s"
        )


class TenantBudgetAndTPMLimiter:
    """Two-phase atomic Redis Lua quota manager enforcing TPM + Daily USD spend limits."""

    def __init__(
        self,
        redis_client: Any | None,
        tpm_limit: int = 120_000,
        daily_usd_budget: float = 50.0,
        key_prefix: str = "gw:quota",
    ) -> None:
        self._redis = redis_client
        self._tpm_limit = tpm_limit
        self._daily_budget = daily_usd_budget
        self._key_prefix = key_prefix
        self._reserve_script = redis_client.register_script(_RESERVE_QUOTA_LUA) if redis_client else None
        self._reconcile_script = (
            redis_client.register_script(_RECONCILE_QUOTA_LUA) if redis_client else None
        )
        self._lua_broken = False
        self._lock = asyncio.Lock()
        self._local_tpm: dict[str, tuple[float, float]] = {}
        self._local_usd: dict[str, float] = {}

    @staticmethod
    def _day_tag() -> str:
        return datetime.now(UTC).strftime("%Y-%m-%d")

    async def reserve(
        self,
        tenant_id: str,
        estimated_tokens: int,
        estimated_max_usd: float,
    ) -> QuotaReservation:
        now = time.time()
        day = self._day_tag()
        tpm_key = f"{self._key_prefix}:tpm:{tenant_id}"
        usd_key = f"{self._key_prefix}:usd:{tenant_id}:{day}"

        if self._reserve_script is not None and not self._lua_broken:
            try:
                res = await self._reserve_script(
                    keys=[tpm_key, usd_key],
                    args=[
                        self._tpm_limit,
                        self._daily_budget,
                        now,
                        estimated_tokens,
                        estimated_max_usd,
                        86400,
                    ],
                )
                return QuotaReservation(
                    allowed=bool(int(res[0])),
                    reason=str(res[1]),
                    remaining_tpm_tokens=float(res[2]),
                    daily_usd_spent=float(res[3]),
                    daily_usd_limit=self._daily_budget,
                    retry_after_sec=float(res[4]),
                    reserved_tokens=estimated_tokens if int(res[0]) else 0,
                    reserved_usd=estimated_max_usd if int(res[0]) else 0.0,
                )
            except Exception:
                self._lua_broken = True

        async with self._lock:
            avail, last = self._local_tpm.get(tenant_id, (float(self._tpm_limit), now))
            rate = self._tpm_limit / 60.0
            avail = min(float(self._tpm_limit), avail + max(0.0, now - last) * rate)
            spent = self._local_usd.get(f"{tenant_id}:{day}", 0.0)

            if avail < estimated_tokens:
                self._local_tpm[tenant_id] = (avail, now)
                return QuotaReservation(
                    allowed=False,
                    reason="tpm_limit_exceeded",
                    remaining_tpm_tokens=avail,
                    daily_usd_spent=spent,
                    daily_usd_limit=self._daily_budget,
                    retry_after_sec=max(0.1, (estimated_tokens - avail) / rate),
                    reserved_tokens=0,
                    reserved_usd=0.0,
                )
            if spent + estimated_max_usd > self._daily_budget:
                self._local_tpm[tenant_id] = (avail, now)
                return QuotaReservation(
                    allowed=False,
                    reason="daily_budget_exceeded",
                    remaining_tpm_tokens=avail,
                    daily_usd_spent=spent,
                    daily_usd_limit=self._daily_budget,
                    retry_after_sec=60.0,
                    reserved_tokens=0,
                    reserved_usd=0.0,
                )

            avail -= estimated_tokens
            spent += estimated_max_usd
            self._local_tpm[tenant_id] = (avail, now)
            self._local_usd[f"{tenant_id}:{day}"] = spent
            return QuotaReservation(
                allowed=True,
                reason="ok",
                remaining_tpm_tokens=avail,
                daily_usd_spent=spent,
                daily_usd_limit=self._daily_budget,
                retry_after_sec=0.0,
                reserved_tokens=estimated_tokens,
                reserved_usd=estimated_max_usd,
            )

    async def reconcile(
        self,
        tenant_id: str,
        reserved_tokens: int,
        actual_tokens: int,
        reserved_usd: float,
        actual_usd: float,
    ) -> None:
        if reserved_tokens == 0 and reserved_usd == 0.0:
            return
        day = self._day_tag()
        token_delta = reserved_tokens - actual_tokens
        usd_delta = reserved_usd - actual_usd
        tpm_key = f"{self._key_prefix}:tpm:{tenant_id}"
        usd_key = f"{self._key_prefix}:usd:{tenant_id}:{day}"

        if self._reconcile_script is not None and not self._lua_broken:
            try:
                await self._reconcile_script(
                    keys=[tpm_key, usd_key],
                    args=[self._tpm_limit, token_delta, usd_delta, 86400],
                )
                return
            except Exception:
                self._lua_broken = True

        async with self._lock:
            avail, last = self._local_tpm.get(tenant_id, (float(self._tpm_limit), time.time()))
            self._local_tpm[tenant_id] = (
                max(0.0, min(float(self._tpm_limit), avail + token_delta)),
                last,
            )
            key = f"{tenant_id}:{day}"
            self._local_usd[key] = max(0.0, self._local_usd.get(key, 0.0) - usd_delta)

    async def inspect(self, tenant_id: str) -> dict[str, float]:
        day = self._day_tag()
        now = time.time()
        tpm_key = f"{self._key_prefix}:tpm:{tenant_id}"
        usd_key = f"{self._key_prefix}:usd:{tenant_id}:{day}"
        if self._redis is not None and not self._lua_broken:
            try:
                tpm_raw = await self._redis.hmget(tpm_key, "tokens", "last_refill")
                usd_raw = await self._redis.get(usd_key)
                if tpm_raw[0] is not None:
                    elapsed = max(0.0, now - float(tpm_raw[1] or now))
                    avail = min(
                        float(self._tpm_limit),
                        float(tpm_raw[0]) + elapsed * (self._tpm_limit / 60.0),
                    )
                else:
                    avail = float(self._tpm_limit)
                spent = float(usd_raw or 0.0)
                return {
                    "tpm_limit": float(self._tpm_limit),
                    "tpm_remaining": round(avail, 1),
                    "daily_usd_limit": self._daily_budget,
                    "daily_usd_spent": round(spent, 6),
                }
            except Exception:
                pass
        avail, _ = self._local_tpm.get(tenant_id, (float(self._tpm_limit), now))
        spent = self._local_usd.get(f"{tenant_id}:{day}", 0.0)
        return {
            "tpm_limit": float(self._tpm_limit),
            "tpm_remaining": round(avail, 1),
            "daily_usd_limit": self._daily_budget,
            "daily_usd_spent": round(spent, 6),
        }
