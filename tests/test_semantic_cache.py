from __future__ import annotations

import asyncio

import fakeredis.aioredis
import pytest

from gateway.cache.embeddings import HashNgramEmbedder
from gateway.cache.semantic_cache import SemanticCache
from gateway.cache.vector_store import InMemoryVectorCacheStore
from gateway.schemas import ChatMessage


@pytest.mark.asyncio
async def test_exact_semantic_bypass_and_ttl() -> None:
    redis_client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = InMemoryVectorCacheStore(max_entries=2)
    embedder = HashNgramEmbedder(dimension=384)
    cache = SemanticCache(
        redis_client=redis_client,
        vector_store=store,
        embedder=embedder,
        similarity_threshold=0.70,
        ttl_seconds=1,
        max_temperature=0.3,
    )

    msgs = [ChatMessage(role="user", content="Explain Redis eviction policies in production")]
    miss = await cache.lookup(msgs, temperature=0.1, requested_model="auto")
    assert miss.status == "MISS"

    await cache.store(
        messages=msgs,
        requested_model="auto",
        resolved_model="mock-fast-8b",
        provider="mock_primary",
        response_content="Redis supports volatile-lru, allkeys-lru, and noeviction.",
        prompt_tokens=10,
        completion_tokens=12,
        query_embedding=miss.query_embedding,
    )

    # 1. Exact hit
    exact = await cache.lookup(msgs, temperature=0.1, requested_model="auto")
    assert exact.status == "EXACT_HIT"
    assert exact.entry is not None

    # 2. Semantic paraphrase hit
    paraphrase = [ChatMessage(role="user", content="How do Redis eviction policies work in production?")]
    sem = await cache.lookup(paraphrase, temperature=0.1, requested_model="auto")
    assert sem.status == "SEMANTIC_HIT"
    assert sem.similarity is not None and sem.similarity >= 0.70

    # 3. High temperature bypasses cache
    bypass = await cache.lookup(msgs, temperature=0.9, requested_model="auto")
    assert bypass.status == "BYPASS"

    # 4. TTL expiration clears entries
    await asyncio.sleep(1.1)
    expired = await cache.lookup(msgs, temperature=0.1, requested_model="auto")
    assert expired.status == "MISS"
    await redis_client.aclose()
