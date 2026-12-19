from __future__ import annotations

from gateway.config import Settings
from gateway.providers.registry import build_model_catalog
from gateway.routing.complexity import score_prompt_complexity
from gateway.routing.router import ModelRouter
from gateway.schemas import ChatCompletionRequest, ChatMessage


def test_simple_vs_complex_routing() -> None:
    settings = Settings()
    catalog = build_model_catalog(settings)
    router = ModelRouter(
        catalog=catalog,
        default_fast_model="mock-fast-8b",
        default_frontier_model="mock-frontier-70b",
        complexity_threshold=0.42,
    )

    simple_req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="What is the HTTP status code for Not Found?")],
    )
    simple_decision = router.route(simple_req)
    assert simple_decision.primary.tier == "fast"
    assert simple_decision.primary.model_id == "mock-fast-8b"
    assert len(simple_decision.fallbacks) == 1
    assert simple_decision.fallbacks[0].model_id == "mock-backup-8b"

    complex_req = ChatCompletionRequest(
        model="auto",
        messages=[
            ChatMessage(
                role="user",
                content=(
                    "Architect a distributed Raft consensus storage engine, compare trade-offs "
                    "with Paxos, debug this deadlock, and analyze time complexity:\n"
                    "```python\nasync def acquire_lock(node): pass\n```\n"
                    "Must include formal edge cases and invariants."
                ),
            )
        ],
    )
    complex_decision = router.route(complex_req)
    assert complex_decision.complexity.score >= 0.42
    assert complex_decision.primary.tier == "frontier"
    assert complex_decision.primary.model_id == "mock-frontier-70b"


def test_policy_overrides() -> None:
    settings = Settings()
    catalog = build_model_catalog(settings)
    router = ModelRouter(
        catalog=catalog,
        default_fast_model="mock-fast-8b",
        default_frontier_model="mock-frontier-70b",
    )

    req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Hi there")],
        routing_policy="quality_first",
    )
    assert router.route(req).primary.model_id == "mock-frontier-70b"

    assessment = score_prompt_complexity(req.messages)
    assert assessment.recommended_tier == "fast"
