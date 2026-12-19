from __future__ import annotations

from pathlib import Path

from gateway.routing.complexity import HybridMLComplexityScorer
from gateway.schemas import ChatMessage


def test_calibrated_ml_router_loads_and_scores() -> None:
    artifact = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "gateway"
        / "routing"
        / "artifacts"
        / "router_model.joblib"
    )
    scorer = HybridMLComplexityScorer(artifact_path=artifact)
    assert scorer.is_ml_loaded is True

    simple = scorer.score(
        [ChatMessage(role="user", content="What is the default port for Redis?")],
        threshold=0.48,
    )
    assert simple.recommended_tier == "fast"
    assert simple.score < 0.35

    hard = scorer.score(
        [
            ChatMessage(
                role="user",
                content=(
                    "Architect a multi-region payment ledger with fencing tokens and prove "
                    "why Raft bounds split-brain divergence under network partitions."
                ),
            )
        ],
        threshold=0.48,
    )
    assert hard.recommended_tier == "frontier"
    assert hard.score >= 0.48
