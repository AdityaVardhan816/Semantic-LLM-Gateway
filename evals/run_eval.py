from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import fakeredis.aioredis

from gateway.cache.embeddings import build_embedder
from gateway.cache.semantic_cache import SemanticCache
from gateway.cache.vector_store import USearchVectorCacheStore
from gateway.config import Settings
from gateway.providers.registry import build_model_catalog
from gateway.routing.complexity import HybridMLComplexityScorer
from gateway.routing.router import ModelRouter
from gateway.schemas import ChatCompletionRequest, ChatMessage


async def main() -> int:
    dataset_path = Path(__file__).parent / "golden_prompts.json"
    data = json.loads(dataset_path.read_text(encoding="utf-8"))

    settings = Settings(embedding_backend="fastembed", vector_store_backend="usearch")
    catalog = build_model_catalog(settings)
    scorer = HybridMLComplexityScorer(artifact_path=settings.router_artifact_path)
    router = ModelRouter(
        catalog=catalog,
        default_fast_model="mock-fast-8b",
        default_frontier_model="mock-frontier-70b",
        complexity_threshold=settings.complexity_threshold,
        scorer=scorer,
        router_mode=settings.router_mode,
    )

    routing_correct = 0
    routing_cases = data["routing_cases"]
    for case in routing_cases:
        req = ChatCompletionRequest(
            model="auto",
            messages=[ChatMessage(role="user", content=case["prompt"])],
        )
        decision = router.route(req)
        ok = decision.primary.tier == case["expected_tier"]
        routing_correct += int(ok)
        print(
            f"[ROUTE {case['id']}] expected={case['expected_tier']} got={decision.primary.tier} "
            f"score={decision.complexity.score:.3f} backend={decision.complexity.backend} ok={ok}"
        )

    routing_acc = routing_correct / len(routing_cases)

    redis_client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    embedder = build_embedder(settings.embedding_backend, settings.embedding_model)
    threshold = 0.70 if settings.embedding_backend == "hash_ngram" else 0.85
    cache = SemanticCache(
        redis_client=redis_client,
        vector_store=USearchVectorCacheStore(embedding_dim=384, max_entries=1000),
        embedder=embedder,
        similarity_threshold=threshold,
        enable_anti_poison_guard=True,
    )

    sem_correct = 0
    sem_pairs = data["semantic_pairs"]
    for idx, pair in enumerate(sem_pairs):
        await cache._vector_store.clear()
        seed_msgs = [ChatMessage(role="user", content=pair["seed"])]
        await cache.store(
            messages=seed_msgs,
            requested_model="auto",
            resolved_model="mock-fast-8b",
            provider="mock_primary",
            response_content="Cached answer",
            prompt_tokens=20,
            completion_tokens=40,
        )
        res = await cache.lookup(
            [ChatMessage(role="user", content=pair["paraphrase"])],
            temperature=0.1,
            requested_model="auto",
        )
        matched = res.status in ("EXACT_HIT", "SEMANTIC_HIT")
        ok = matched == pair["should_match"]
        sem_correct += int(ok)
        print(
            f"[CACHE p{idx+1}] expected_match={pair['should_match']} got={res.status} "
            f"sim={res.similarity} ok={ok}"
        )

    # Adversarial anti-poisoning checks under real ONNX BGE-small embeddings
    adversarial_pairs = [
        ("What is the capital of France?", "What is the capital of Germany?"),
        ("Write a binary search in Python", "Write a binary search in Rust"),
        ("Convert 42 Celsius to Fahrenheit", "Convert 100 Celsius to Fahrenheit"),
        ("Show Redis caching with persistence", "Show Redis caching without persistence"),
    ]
    anti_poison_correct = 0
    for idx, (seed_q, adv_q) in enumerate(adversarial_pairs):
        await cache._vector_store.clear()
        await cache.store(
            messages=[ChatMessage(role="user", content=seed_q)],
            requested_model="auto",
            resolved_model="mock-fast-8b",
            provider="mock_primary",
            response_content="Seed response",
            prompt_tokens=10,
            completion_tokens=10,
        )
        res = await cache.lookup(
            [ChatMessage(role="user", content=adv_q)],
            temperature=0.1,
            requested_model="auto",
        )
        ok = res.status == "MISS"
        anti_poison_correct += int(ok)
        print(
            f"[ANTI-POISON a{idx+1}] status={res.status} reason={res.anti_poison_rejected_reason} ok={ok}"
        )

    sem_acc = sem_correct / len(sem_pairs)
    anti_poison_acc = anti_poison_correct / len(adversarial_pairs)
    await redis_client.aclose()

    print(
        f"\nSummary: ml_routing_accuracy={routing_acc:.1%}, "
        f"semantic_cache_accuracy={sem_acc:.1%}, "
        f"anti_poison_accuracy={anti_poison_acc:.1%}"
    )
    if routing_acc < 0.85 or sem_acc < 0.80 or anti_poison_acc < 1.0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
