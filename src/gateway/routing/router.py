from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from gateway.routing.complexity import (
    ComplexityAssessment,
    HybridMLComplexityScorer,
)
from gateway.schemas import ChatCompletionRequest


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    provider: str
    tier: Literal["fast", "frontier"]
    input_cost_per_1m_usd: float
    output_cost_per_1m_usd: float
    fallback_model_id: str | None = None
    fallback_provider: str | None = None


@dataclass(frozen=True)
class RoutingDecision:
    primary: ModelSpec
    fallbacks: list[ModelSpec]
    complexity: ComplexityAssessment
    policy_used: str
    shadow_candidate: ModelSpec | None = None


class ModelRouter:
    """Cost-aware, calibrated ML & adaptive policy router with failover chains."""

    def __init__(
        self,
        catalog: dict[str, ModelSpec],
        default_fast_model: str,
        default_frontier_model: str,
        complexity_threshold: float = 0.48,
        scorer: HybridMLComplexityScorer | None = None,
        router_mode: Literal["hybrid_ml", "heuristic"] = "hybrid_ml",
    ) -> None:
        self.catalog = catalog
        self.default_fast_model = default_fast_model
        self.default_frontier_model = default_frontier_model
        self.complexity_threshold = complexity_threshold
        self.scorer = scorer or HybridMLComplexityScorer()
        self.router_mode = router_mode

    def estimate_cost_usd(
        self, model_id: str, prompt_tokens: int, completion_tokens: int
    ) -> float:
        spec = self.catalog.get(model_id)
        if spec is None:
            return 0.0
        input_cost = (prompt_tokens / 1_000_000) * spec.input_cost_per_1m_usd
        output_cost = (completion_tokens / 1_000_000) * spec.output_cost_per_1m_usd
        return round(input_cost + output_cost, 8)

    def estimate_frontier_baseline_cost(
        self, prompt_tokens: int, completion_tokens: int
    ) -> float:
        return self.estimate_cost_usd(
            self.default_frontier_model, prompt_tokens, completion_tokens
        )

    def _build_fallbacks(self, primary: ModelSpec) -> list[ModelSpec]:
        fallbacks: list[ModelSpec] = []
        visited = {primary.model_id}
        curr = primary
        while curr.fallback_model_id and curr.fallback_model_id not in visited:
            nxt = self.catalog.get(curr.fallback_model_id)
            if nxt is None:
                break
            fallbacks.append(nxt)
            visited.add(nxt.model_id)
            curr = nxt
        return fallbacks

    def route(
        self,
        request: ChatCompletionRequest,
        default_policy: str = "cost_aware",
    ) -> RoutingDecision:
        complexity = self.scorer.score(
            request.messages,
            threshold=self.complexity_threshold,
            mode=self.router_mode,
        )
        policy = request.routing_policy or default_policy

        if request.model != "auto" and request.model in self.catalog:
            primary = self.catalog[request.model]
            return RoutingDecision(
                primary=primary,
                fallbacks=self._build_fallbacks(primary),
                complexity=complexity,
                policy_used="pinned",
            )

        shadow_candidate: ModelSpec | None = None
        if policy == "quality_first":
            chosen_id = self.default_frontier_model
        elif policy == "latency_first":
            chosen_id = self.default_fast_model
        else:
            chosen_id = (
                self.default_frontier_model
                if complexity.recommended_tier == "frontier"
                else self.default_fast_model
            )
            # Adaptive uncertainty band: fast-routed queries near decision boundary trigger shadow check
            if (
                policy == "adaptive"
                and chosen_id == self.default_fast_model
                and complexity.score >= max(0.20, self.complexity_threshold - 0.18)
            ):
                shadow_candidate = self.catalog.get(self.default_frontier_model)

        primary = self.catalog[chosen_id]
        return RoutingDecision(
            primary=primary,
            fallbacks=self._build_fallbacks(primary),
            complexity=complexity,
            policy_used=policy,
            shadow_candidate=shadow_candidate,
        )
