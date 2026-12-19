from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from gateway.cache.anti_poison import verify_semantic_equivalence
from gateway.cache.embeddings import EmbeddingProvider
from gateway.cache.vector_store import CachedEntry, VectorCacheStore
from gateway.metrics import (
    ANTI_POISON_REJECTIONS_TOTAL,
    CACHE_OPERATIONS_TOTAL,
    STAGE_DURATION_SECONDS,
)
from gateway.schemas import ChatMessage


@dataclass(frozen=True)
class CacheLookupResult:
    status: Literal["EXACT_HIT", "SEMANTIC_HIT", "MISS", "BYPASS"]
    entry: CachedEntry | None = None
    similarity: float | None = None
    anti_poison_rejected_reason: str | None = None
    query_embedding: np.ndarray | None = None
    stage_timings_ms: dict[str, float] = field(default_factory=dict)


def canonicalize_messages(messages: list[ChatMessage]) -> str:
    """Normalize prompt text for exact hashing & singleflight coalescing."""
    return "\n".join(f"{m.role}:{' '.join(m.content.split())}" for m in messages)


def extract_last_user_prompt(messages: list[ChatMessage]) -> str:
    system_parts = [m.content.strip() for m in messages if m.role == "system"]
    user_parts = [m.content.strip() for m in messages if m.role == "user"]
    target = user_parts[-1] if user_parts else canonicalize_messages(messages)
    if system_parts:
        return f"{' '.join(system_parts)} || {target}"
    return target


class SemanticCache:
    """Two-tier Exact (Redis) + HNSW Semantic Vector Cache with Anti-Poisoning Verification."""

    def __init__(
        self,
        redis_client: Any | None,
        vector_store: VectorCacheStore,
        embedder: EmbeddingProvider,
        similarity_threshold: float = 0.88,
        ttl_seconds: int = 3600,
        max_temperature: float = 0.3,
        enable_anti_poison_guard: bool = True,
    ) -> None:
        self._redis = redis_client
        self._vector_store = vector_store
        self._embedder = embedder
        self._threshold = similarity_threshold
        self._ttl_seconds = ttl_seconds
        self._max_temperature = max_temperature
        self._enable_anti_poison = enable_anti_poison_guard

    @staticmethod
    def build_flight_key(messages: list[ChatMessage], model_scope: str) -> str:
        canonical = canonicalize_messages(messages)
        return hashlib.sha256(f"{model_scope}::{canonical}".encode()).hexdigest()

    def _exact_key(self, canonical_prompt: str, model_scope: str) -> str:
        digest = hashlib.sha256(f"{model_scope}::{canonical_prompt}".encode()).hexdigest()
        return f"gw:exact:{digest}"

    async def lookup(
        self,
        messages: list[ChatMessage],
        temperature: float,
        requested_model: str,
        bypass: bool = False,
        resolved_model_scope: str | None = None,
    ) -> CacheLookupResult:
        timings: dict[str, float] = {}
        if bypass or temperature > self._max_temperature:
            CACHE_OPERATIONS_TOTAL.labels(tier="all", outcome="bypass").inc()
            return CacheLookupResult(status="BYPASS", stage_timings_ms=timings)

        canonical = canonicalize_messages(messages)
        model_scope = (
            resolved_model_scope
            if resolved_model_scope is not None
            else (None if requested_model == "auto" else requested_model)
        )
        exact_key = self._exact_key(canonical, model_scope or "auto")

        # Tier 1: Exact Redis SHA-256 fast path
        if self._redis is not None:
            t_ex = time.perf_counter()
            raw = await self._redis.get(exact_key)
            ex_ms = (time.perf_counter() - t_ex) * 1000.0
            timings["exact_cache_ms"] = round(ex_ms, 3)
            STAGE_DURATION_SECONDS.labels(stage="exact_cache").observe(ex_ms / 1000.0)
            if raw is not None:
                data = json.loads(raw)
                CACHE_OPERATIONS_TOTAL.labels(tier="exact", outcome="hit").inc()
                return CacheLookupResult(
                    status="EXACT_HIT",
                    similarity=1.0,
                    entry=CachedEntry(
                        cache_key=exact_key,
                        prompt_text=canonical,
                        embedding=np.empty(0, dtype=np.float32),
                        response_content=data["response_content"],
                        model=data["model"],
                        provider=data["provider"],
                        prompt_tokens=data["prompt_tokens"],
                        completion_tokens=data["completion_tokens"],
                        created_at=data["created_at"],
                        expires_at=data["expires_at"],
                    ),
                    stage_timings_ms=timings,
                )

        # Tier 2: Dense embedding + HNSW ANN search + Anti-Poisoning verification
        prompt_for_embed = extract_last_user_prompt(messages)
        t_emb = time.perf_counter()
        query_emb = await self._embedder.embed(prompt_for_embed)
        emb_ms = (time.perf_counter() - t_emb) * 1000.0
        timings["embedding_ms"] = round(emb_ms, 3)
        STAGE_DURATION_SECONDS.labels(stage="embedding").observe(emb_ms / 1000.0)

        anti_poison_reason: str | None = None
        if len(messages) <= 2:
            t_ann = time.perf_counter()
            match = await self._vector_store.search(
                query_embedding=query_emb,
                threshold=self._threshold,
                model_scope=model_scope,
            )
            ann_ms = (time.perf_counter() - t_ann) * 1000.0
            timings["ann_search_ms"] = round(ann_ms, 3)
            STAGE_DURATION_SECONDS.labels(stage="ann_search").observe(ann_ms / 1000.0)

            if match is not None:
                if self._enable_anti_poison:
                    t_ap = time.perf_counter()
                    decision = verify_semantic_equivalence(
                        prompt_for_embed, match.entry.prompt_text
                    )
                    timings["anti_poison_ms"] = round((time.perf_counter() - t_ap) * 1000.0, 3)
                    if not decision.is_equivalent:
                        anti_poison_reason = decision.rejection_reason or "slot_mismatch"
                        ANTI_POISON_REJECTIONS_TOTAL.labels(reason=anti_poison_reason).inc()
                        CACHE_OPERATIONS_TOTAL.labels(
                            tier="semantic", outcome="anti_poison_reject"
                        ).inc()
                        return CacheLookupResult(
                            status="MISS",
                            anti_poison_rejected_reason=anti_poison_reason,
                            query_embedding=query_emb,
                            stage_timings_ms=timings,
                        )

                CACHE_OPERATIONS_TOTAL.labels(tier="semantic", outcome="hit").inc()
                return CacheLookupResult(
                    status="SEMANTIC_HIT",
                    entry=match.entry,
                    similarity=match.similarity,
                    query_embedding=query_emb,
                    stage_timings_ms=timings,
                )

        CACHE_OPERATIONS_TOTAL.labels(tier="all", outcome="miss").inc()
        return CacheLookupResult(
            status="MISS",
            anti_poison_rejected_reason=anti_poison_reason,
            query_embedding=query_emb,
            stage_timings_ms=timings,
        )

    async def store(
        self,
        messages: list[ChatMessage],
        requested_model: str,
        resolved_model: str,
        provider: str,
        response_content: str,
        prompt_tokens: int,
        completion_tokens: int,
        query_embedding: np.ndarray | None = None,
        use_resolved_scope: bool = False,
    ) -> None:
        now = time.time()
        expires_at = now + self._ttl_seconds
        canonical = canonicalize_messages(messages)
        model_scope = (
            resolved_model
            if use_resolved_scope
            else (None if requested_model == "auto" else requested_model)
        )
        exact_key = self._exact_key(canonical, model_scope or "auto")

        if self._redis is not None:
            payload = json.dumps(
                {
                    "response_content": response_content,
                    "model": resolved_model,
                    "provider": provider,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "created_at": now,
                    "expires_at": expires_at,
                }
            )
            await self._redis.set(exact_key, payload, ex=self._ttl_seconds)

        if len(messages) <= 2:
            prompt_for_embed = extract_last_user_prompt(messages)
            emb = (
                query_embedding
                if query_embedding is not None
                else await self._embedder.embed(prompt_for_embed)
            )
            entry = CachedEntry(
                cache_key=exact_key,
                prompt_text=prompt_for_embed,
                embedding=emb,
                response_content=response_content,
                model=resolved_model,
                provider=provider,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                created_at=now,
                expires_at=expires_at,
            )
            await self._vector_store.upsert(entry)

    async def stats(self) -> dict[str, int | float | bool]:
        return {
            "vector_entries": await self._vector_store.size(),
            "similarity_threshold": self._threshold,
            "ttl_seconds": self._ttl_seconds,
            "anti_poison_enabled": self._enable_anti_poison,
        }
