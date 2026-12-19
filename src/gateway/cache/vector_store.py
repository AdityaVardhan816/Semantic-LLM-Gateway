from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

if TYPE_CHECKING:
    from usearch.index import Matches


@dataclass
class CachedEntry:
    cache_key: str
    prompt_text: str
    embedding: np.ndarray
    response_content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    created_at: float
    expires_at: float


@dataclass(frozen=True)
class VectorMatch:
    entry: CachedEntry
    similarity: float


class VectorCacheStore(Protocol):
    """Abstract storage interface for semantic vector lookups."""

    async def search(
        self, query_embedding: np.ndarray, threshold: float, model_scope: str | None = None
    ) -> VectorMatch | None: ...

    async def upsert(self, entry: CachedEntry) -> None: ...

    async def size(self) -> int: ...

    async def clear(self) -> None: ...


class InMemoryVectorCacheStore:
    """Thread-safe vectorized cosine similarity cache with TTL & LRU eviction."""

    def __init__(self, max_entries: int = 10_000) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[str, CachedEntry] = OrderedDict()
        self._lock = asyncio.Lock()
        self._cached_keys: list[str] = []
        self._cached_matrix: np.ndarray | None = None

    def _invalidate_matrix(self) -> None:
        self._cached_matrix = None
        self._cached_keys = []

    def _purge_expired_locked(self, now: float) -> None:
        expired = [k for k, v in self._entries.items() if v.expires_at <= now]
        if expired:
            for k in expired:
                del self._entries[k]
            self._invalidate_matrix()

    async def search(
        self,
        query_embedding: np.ndarray,
        threshold: float,
        model_scope: str | None = None,
    ) -> VectorMatch | None:
        now = time.time()
        async with self._lock:
            self._purge_expired_locked(now)
            if not self._entries:
                return None

            if model_scope is None:
                if self._cached_matrix is None:
                    self._cached_keys = list(self._entries.keys())
                    self._cached_matrix = np.stack(
                        [self._entries[k].embedding for k in self._cached_keys], axis=0
                    )
                sims = self._cached_matrix @ query_embedding
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])
                if best_sim >= threshold:
                    matched = self._entries[self._cached_keys[best_idx]]
                    self._entries.move_to_end(matched.cache_key)
                    self._invalidate_matrix()
                    return VectorMatch(entry=matched, similarity=round(best_sim, 4))
                return None

            candidates = [e for e in self._entries.values() if e.model == model_scope]
            if not candidates:
                return None

            matrix = np.stack([c.embedding for c in candidates], axis=0)
            sims = matrix @ query_embedding
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

            if best_sim >= threshold:
                matched = candidates[best_idx]
                self._entries.move_to_end(matched.cache_key)
                self._invalidate_matrix()
                return VectorMatch(entry=matched, similarity=round(best_sim, 4))
            return None

    async def upsert(self, entry: CachedEntry) -> None:
        now = time.time()
        async with self._lock:
            self._purge_expired_locked(now)
            if entry.cache_key in self._entries:
                self._entries.move_to_end(entry.cache_key)
            self._entries[entry.cache_key] = entry
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
            self._invalidate_matrix()

    async def size(self) -> int:
        async with self._lock:
            self._purge_expired_locked(time.time())
            return len(self._entries)

    async def clear(self) -> None:
        async with self._lock:
            self._entries.clear()
            self._invalidate_matrix()


class USearchVectorCacheStore:
    """Sub-millisecond HNSW Approximate Nearest Neighbor semantic store backed by USearch."""

    def __init__(self, embedding_dim: int = 384, max_entries: int = 20_000) -> None:
        from usearch.index import Index

        self._dim = embedding_dim
        self._max_entries = max_entries
        self._index = Index(ndim=embedding_dim, metric="cos", dtype="f32")
        self._next_label: int = 1
        self._key_to_label: dict[str, int] = {}
        self._label_to_entry: OrderedDict[int, CachedEntry] = OrderedDict()
        self._lock = asyncio.Lock()

    def _remove_label_locked(self, label: int) -> None:
        entry = self._label_to_entry.pop(label, None)
        if entry is not None:
            self._key_to_label.pop(entry.cache_key, None)
        with contextlib.suppress(Exception):
            self._index.remove(label)

    def _purge_expired_locked(self, now: float) -> None:
        expired = [lbl for lbl, e in self._label_to_entry.items() if e.expires_at <= now]
        for lbl in expired:
            self._remove_label_locked(lbl)

    async def search(
        self,
        query_embedding: np.ndarray,
        threshold: float,
        model_scope: str | None = None,
    ) -> VectorMatch | None:
        now = time.time()
        q = np.asarray(query_embedding, dtype=np.float32)
        async with self._lock:
            self._purge_expired_locked(now)
            if not self._label_to_entry:
                return None

            k = min(8, len(self._label_to_entry))
            matches = cast("Matches", self._index.search(q, k))
            for raw_lbl, raw_dist in zip(
                matches.keys.tolist(), matches.distances.tolist(), strict=False
            ):
                lbl = int(raw_lbl)
                sim = 1.0 - float(raw_dist)
                if sim < threshold:
                    break
                entry = self._label_to_entry.get(lbl)
                if entry is None:
                    continue
                if model_scope is not None and entry.model != model_scope:
                    continue
                self._label_to_entry.move_to_end(lbl)
                return VectorMatch(entry=entry, similarity=round(sim, 4))
            return None

    async def upsert(self, entry: CachedEntry) -> None:
        now = time.time()
        vec = np.asarray(entry.embedding, dtype=np.float32)
        async with self._lock:
            self._purge_expired_locked(now)
            old_lbl = self._key_to_label.get(entry.cache_key)
            if old_lbl is not None:
                self._remove_label_locked(old_lbl)

            while len(self._label_to_entry) >= self._max_entries:
                oldest_lbl, _ = next(iter(self._label_to_entry.items()))
                self._remove_label_locked(oldest_lbl)

            lbl = self._next_label
            self._next_label += 1
            self._index.add(lbl, vec)
            self._key_to_label[entry.cache_key] = lbl
            self._label_to_entry[lbl] = entry

    async def size(self) -> int:
        async with self._lock:
            self._purge_expired_locked(time.time())
            return len(self._label_to_entry)

    async def clear(self) -> None:
        from usearch.index import Index

        async with self._lock:
            self._index = Index(ndim=self._dim, metric="cos", dtype="f32")
            self._key_to_label.clear()
            self._label_to_entry.clear()
            self._next_label = 1


class PgVectorCacheStore:
    """Production PostgreSQL + pgvector semantic cache store using HNSW cosine distance (<=>)."""

    def __init__(self, dsn: str, embedding_dim: int = 384) -> None:
        from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

        self._engine: AsyncEngine = create_async_engine(dsn, pool_size=10, max_overflow=20)
        self._dim = embedding_dim
        self._initialized = False

    async def initialize(self) -> None:
        if self._initialized:
            return
        from sqlalchemy import text

        async with self._engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(
                text(
                    f"""
                    CREATE TABLE IF NOT EXISTS semantic_cache (
                        cache_key TEXT PRIMARY KEY,
                        prompt_text TEXT NOT NULL,
                        embedding vector({self._dim}) NOT NULL,
                        payload_json TEXT NOT NULL,
                        model TEXT NOT NULL,
                        expires_at DOUBLE PRECISION NOT NULL
                    )
                    """
                )
            )
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_semantic_cache_exp ON semantic_cache (expires_at)"
                )
            )
            await conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_semantic_cache_hnsw "
                    "ON semantic_cache USING hnsw (embedding vector_cosine_ops)"
                )
            )
        self._initialized = True

    async def search(
        self,
        query_embedding: np.ndarray,
        threshold: float,
        model_scope: str | None = None,
    ) -> VectorMatch | None:
        await self.initialize()
        from sqlalchemy import text

        vec_literal = "[" + ",".join(f"{float(x):.6f}" for x in query_embedding.tolist()) + "]"
        now = time.time()
        sql = """
            SELECT cache_key, prompt_text, payload_json, expires_at,
                   1.0 - (embedding <=> CAST(:qvec AS vector)) AS similarity
            FROM semantic_cache
            WHERE expires_at > :now
              AND (:model_scope IS NULL OR model = :model_scope)
            ORDER BY embedding <=> CAST(:qvec AS vector) ASC
            LIMIT 1
        """
        async with self._engine.connect() as conn:
            row = (
                await conn.execute(
                    text(sql), {"qvec": vec_literal, "now": now, "model_scope": model_scope}
                )
            ).mappings().first()

        if row is None or float(row["similarity"]) < threshold:
            return None

        payload: dict[str, Any] = json.loads(row["payload_json"])
        entry = CachedEntry(
            cache_key=row["cache_key"],
            prompt_text=row["prompt_text"],
            embedding=query_embedding,
            response_content=payload["response_content"],
            model=payload["model"],
            provider=payload["provider"],
            prompt_tokens=payload["prompt_tokens"],
            completion_tokens=payload["completion_tokens"],
            created_at=payload["created_at"],
            expires_at=float(row["expires_at"]),
        )
        return VectorMatch(entry=entry, similarity=round(float(row["similarity"]), 4))

    async def upsert(self, entry: CachedEntry) -> None:
        await self.initialize()
        from sqlalchemy import text

        vec_literal = "[" + ",".join(f"{float(x):.6f}" for x in entry.embedding.tolist()) + "]"
        payload = json.dumps(
            {
                "response_content": entry.response_content,
                "model": entry.model,
                "provider": entry.provider,
                "prompt_tokens": entry.prompt_tokens,
                "completion_tokens": entry.completion_tokens,
                "created_at": entry.created_at,
            }
        )
        sql = """
            INSERT INTO semantic_cache (cache_key, prompt_text, embedding, payload_json, model, expires_at)
            VALUES (:cache_key, :prompt_text, CAST(:embedding AS vector), :payload_json, :model, :expires_at)
            ON CONFLICT (cache_key) DO UPDATE SET
                payload_json = EXCLUDED.payload_json,
                expires_at = EXCLUDED.expires_at
        """
        async with self._engine.begin() as conn:
            await conn.execute(
                text(sql),
                {
                    "cache_key": entry.cache_key,
                    "prompt_text": entry.prompt_text,
                    "embedding": vec_literal,
                    "payload_json": payload,
                    "model": entry.model,
                    "expires_at": entry.expires_at,
                },
            )

    async def size(self) -> int:
        await self.initialize()
        from sqlalchemy import text

        async with self._engine.connect() as conn:
            count = await conn.scalar(
                text("SELECT COUNT(*) FROM semantic_cache WHERE expires_at > :now"),
                {"now": time.time()},
            )
            return int(count or 0)

    async def clear(self) -> None:
        await self.initialize()
        from sqlalchemy import text

        async with self._engine.begin() as conn:
            await conn.execute(text("TRUNCATE TABLE semantic_cache"))
