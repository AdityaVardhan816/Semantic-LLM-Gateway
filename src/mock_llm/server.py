from __future__ import annotations

import asyncio
import json
import os
import random
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


class MockChatMessage(BaseModel):
    role: str
    content: str


class MockChatRequest(BaseModel):
    model: str = "mock-fast-8b"
    messages: list[MockChatMessage]
    temperature: float = 0.2
    max_tokens: int | None = 512
    stream: bool = False


class ChaosConfig(BaseModel):
    """Per-model or global chaos engineering configuration."""

    base_ttft_ms_fast: float = Field(default=45.0, ge=0.0)
    base_ttft_ms_frontier: float = Field(default=190.0, ge=0.0)
    token_delay_ms: float = Field(default=12.0, ge=0.0)
    failing_models: dict[str, int] = Field(
        default_factory=dict,
        description="Map of model_id -> HTTP status code to force (e.g. {'mock-fast-8b': 503}).",
    )
    random_503_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    random_429_rate: float = Field(default=0.0, ge=0.0, le=1.0)


def _synthesize_reply(model: str, messages: list[MockChatMessage]) -> str:
    user_msg = next((m.content for m in reversed(messages) if m.role == "user"), "")
    low = user_msg.lower()
    is_frontier = "frontier" in model

    if "redis" in low and "eviction" in low:
        if is_frontier:
            return (
                f"[{model} · Frontier Deep-Dive]\n\n"
                "Redis eviction policies govern key removal once `maxmemory` is reached:\n"
                "1. `allkeys-lru` / `allkeys-lfu`: Evicts any key via approximated LRU/LFU sampling (`maxmemory-samples 5`). Best for pure caches.\n"
                "2. `volatile-lru` / `volatile-ttl`: Restricts eviction to keys with an explicit TTL, protecting persistent session/rate-limit keys.\n"
                "3. `noeviction`: Rejects writes with OOM errors once full — critical for transactional state or Redis Lua token buckets.\n\n"
                "Production recommendation: Isolate rate-limiter state (`noeviction`) from semantic caches (`allkeys-lfu`) on separate logical instances so cache growth never triggers 429 quota data loss."
            )
        return (
            f"[{model} · Fast Tier]\n"
            "Redis uses `allkeys-lru` (evict any least-recently-used key), `volatile-lru` (evict only TTL-set keys), "
            "`allkeys-lfu` (frequency-based), and `noeviction` (return write errors when full)."
        )

    if "binary search" in low:
        lang = "Rust" if "rust" in low else "Python"
        if is_frontier:
            if lang == "Rust":
                return (
                    f"[{model} · Frontier Deep-Dive]\n\n"
                    "Overflow-safe Rust binary search (`O(log n)` time, `O(1)` space):\n"
                    "```rust\npub fn binary_search(nums: &[i32], target: i32) -> Option<usize> {\n"
                    "    let (mut lo, mut hi) = (0usize, nums.len());\n"
                    "    while lo < hi {\n"
                    "        let mid = lo + (hi - lo) / 2;\n"
                    "        match nums[mid].cmp(&target) {\n"
                    "            std::cmp::Ordering::Equal => return Some(mid),\n"
                    "            std::cmp::Ordering::Less => lo = mid + 1,\n"
                    "            std::cmp::Ordering::Greater => hi = mid,\n"
                    "        }\n"
                    "    }\n"
                    "    None\n}\n```"
                )
            return (
                f"[{model} · Frontier Deep-Dive]\n\n"
                "Invariant-preserving Python binary search (`O(log n)` time, `O(1)` space):\n"
                "```python\ndef binary_search(nums: list[int], target: int) -> int:\n"
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo <= hi:\n"
                "        mid = lo + (hi - lo) // 2\n"
                "        if nums[mid] == target:\n            return mid\n"
                "        if nums[mid] < target:\n            lo = mid + 1\n"
                "        else:\n            hi = mid - 1\n"
                "    return -1\n```"
            )
        return (
            f"[{model} · Fast Tier]\n"
            f"In {lang}, binary search splits a sorted array in half each step (`lo + (hi - lo) / 2`) "
            f"for O(log n) lookup time and O(1) space."
        )

    if "capital" in low and ("france" in low or "germany" in low):
        country, city = ("Germany", "Berlin") if "germany" in low else ("France", "Paris")
        if is_frontier:
            return (
                f"[{model} · Frontier]\n"
                f"The capital of {country} is {city}. Notice that our Anti-Poisoning Entity Guard prevented a "
                f"false cosine cache hit against other countries sharing identical prompt syntax."
            )
        return f"[{model} · Fast Tier] The capital of {country} is {city}."

    if "raft" in low or "architect" in low or "ledger" in low:
        if is_frontier:
            return (
                f"[{model} · Frontier Architecture Analysis]\n\n"
                "1. **Consensus & Partition Safety:** Raft elects a single leader per monotonic term via quorum (N/2 + 1). Use fencing tokens on storage leases so stale leaders cannot corrupt ledger entries during asymmetric network partitions.\n"
                "2. **Transactional Outbox vs 2PC:** Prefer single-shard PostgreSQL ACID outbox (`FOR UPDATE SKIP LOCKED`) over cross-service 2PC to avoid coordinator blocking on tail failures.\n"
                "3. **Trade-off Summary:** Lower write amplification and bounded recovery latency at the cost of idempotent consumer deduplication."
            )
        return (
            f"[{model} · Fast Tier]\n"
            "Use Raft leader election for quorum consensus, fencing tokens to prevent split-brain writes, and a transactional outbox for reliable event dispatch."
        )

    short = " ".join(user_msg.split())[:140]
    if is_frontier:
        return (
            f"[{model} · Frontier Reasoning]\n\n"
            f"Deep analysis for '{short}':\n"
            "• Use bounded retries with full jitter and per-upstream circuit breakers to isolate tail latency.\n"
            "• Enforce explicit idempotency keys, two-phase quota reservation, and OTel span attribution across every service hop."
        )
    return (
        f"[{model} · Fast Tier]\n"
        f"Concise answer for '{short}': Use bounded retries with jitter, idempotency keys, and connection pooling."
    )


def create_mock_llm_app(initial_chaos: ChaosConfig | None = None) -> FastAPI:
    app = FastAPI(title="Mock LLM Upstream Server", version="0.2.0")
    chaos = initial_chaos or ChaosConfig(
        base_ttft_ms_fast=float(os.getenv("MOCK_FAST_TTFT_MS", "45")),
        base_ttft_ms_frontier=float(os.getenv("MOCK_FRONTIER_TTFT_MS", "190")),
        token_delay_ms=float(os.getenv("MOCK_TOKEN_DELAY_MS", "12")),
    )
    app.state.chaos = chaos

    def _maybe_inject_fault(model: str) -> None:
        if model in app.state.chaos.failing_models:
            code = app.state.chaos.failing_models[model]
            raise HTTPException(
                status_code=code,
                detail=f"Injected chaos failure {code} for model {model}",
            )
        r = random.random()
        if r < app.state.chaos.random_429_rate:
            raise HTTPException(status_code=429, detail="Simulated upstream rate limit")
        if r < app.state.chaos.random_429_rate + app.state.chaos.random_503_rate:
            raise HTTPException(status_code=503, detail="Simulated upstream overload")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "chaos": app.state.chaos.model_dump()}

    @app.post("/admin/chaos")
    async def update_chaos(cfg: ChaosConfig) -> dict[str, Any]:
        app.state.chaos = cfg
        return {"status": "updated", "chaos": cfg.model_dump()}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": "mock-fast-8b", "object": "model"},
                {"id": "mock-backup-8b", "object": "model"},
                {"id": "mock-frontier-70b", "object": "model"},
                {"id": "mock-backup-frontier", "object": "model"},
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        req: MockChatRequest,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _ = authorization
        _maybe_inject_fault(req.model)

        is_frontier = "frontier" in req.model
        ttft_ms = (
            app.state.chaos.base_ttft_ms_frontier
            if is_frontier
            else app.state.chaos.base_ttft_ms_fast
        )
        if ttft_ms > 0:
            await asyncio.sleep(ttft_ms / 1000.0)

        reply = _synthesize_reply(req.model, req.messages)
        prompt_tokens = max(4, sum(len(m.content) for m in req.messages) // 4)
        completion_tokens = max(8, len(reply) // 4)

        if not req.stream:
            if app.state.chaos.token_delay_ms > 0:
                await asyncio.sleep(
                    min(0.35, (completion_tokens * app.state.chaos.token_delay_ms) / 1000.0)
                )
            return {
                "id": f"mockcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }

        async def event_stream() -> AsyncIterator[str]:
            cid = f"mockcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            words = reply.split(" ")
            for i, word in enumerate(words):
                token = word if i == 0 else f" {word}"
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                if app.state.chaos.token_delay_ms > 0:
                    await asyncio.sleep(app.state.chaos.token_delay_ms / 1000.0)

            final_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    return app


app = create_mock_llm_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "mock_llm.server:app",
        host="0.0.0.0",
        port=int(os.getenv("MOCK_LLM_PORT", "8001")),
        log_level="warning",
    )
