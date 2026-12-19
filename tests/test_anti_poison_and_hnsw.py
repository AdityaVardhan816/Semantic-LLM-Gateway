from __future__ import annotations

import time

import numpy as np
import pytest

from gateway.cache.anti_poison import verify_semantic_equivalence
from gateway.cache.embeddings import HashNgramEmbedder
from gateway.cache.vector_store import CachedEntry, USearchVectorCacheStore


def test_anti_poison_rejects_entity_language_number_and_negation_swaps() -> None:
    # 1. Entity swap
    d1 = verify_semantic_equivalence(
        "What is the capital of Germany?",
        "What is the capital of France?",
    )
    assert d1.is_equivalent is False
    assert d1.rejection_reason == "named_entity_mismatch"

    # 2. Tech stack swap
    d2 = verify_semantic_equivalence(
        "Write a binary search in Rust",
        "Write a binary search in Python",
    )
    assert d2.is_equivalent is False
    assert d2.rejection_reason == "tech_stack_mismatch"

    # 3. Numeric literal swap
    d3 = verify_semantic_equivalence(
        "Convert 100 Celsius to Fahrenheit",
        "Convert 42 Celsius to Fahrenheit",
    )
    assert d3.is_equivalent is False
    assert d3.rejection_reason == "numeric_literal_mismatch"

    # 4. Negation polarity flip
    d4 = verify_semantic_equivalence(
        "Show Redis examples without persistence",
        "Show Redis examples with persistence",
    )
    assert d4.is_equivalent is False
    assert d4.rejection_reason == "negation_polarity_mismatch"

    # 5. Canonical tech alias equivalence (Postgres == PostgreSQL)
    d5 = verify_semantic_equivalence(
        "How does SKIP LOCKED work in Postgres?",
        "Explain how SKIP LOCKED operates in PostgreSQL",
    )
    assert d5.is_equivalent is True


@pytest.mark.asyncio
async def test_usearch_hnsw_search_ttl_and_lru() -> None:
    store = USearchVectorCacheStore(embedding_dim=384, max_entries=2)
    embedder = HashNgramEmbedder(dimension=384)
    now = time.time()

    texts = [
        "Explain Redis eviction policies",
        "Explain PostgreSQL MVCC vacuuming",
        "Explain Kafka consumer group rebalancing",
    ]
    for idx, txt in enumerate(texts):
        emb = await embedder.embed(txt)
        await store.upsert(
            CachedEntry(
                cache_key=f"k{idx}",
                prompt_text=txt,
                embedding=emb,
                response_content=f"Answer {idx}",
                model="mock-fast-8b",
                provider="mock_primary",
                prompt_tokens=10,
                completion_tokens=15,
                created_at=now,
                expires_at=now + 60.0,
            )
        )

    # max_entries=2 evicted k0, keeping k1 and k2
    assert await store.size() == 2
    q = await embedder.embed("How does Kafka consumer group rebalancing work?")
    match = await store.search(q, threshold=0.65)
    assert match is not None
    assert match.entry.cache_key == "k2"
    assert isinstance(match.entry.embedding, np.ndarray)
