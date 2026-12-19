from __future__ import annotations

import numpy as np
import structlog

from gateway.cache.embeddings import EmbeddingProvider
from gateway.metrics import SHADOW_AGREEMENT_SCORE, SHADOW_EVALS_TOTAL
from gateway.providers.base import BaseLLMProvider
from gateway.routing.router import ModelSpec
from gateway.schemas import ChatMessage
from gateway.telemetry.ledger import TelemetryLedger

logger = structlog.get_logger(__name__)


async def run_shadow_evaluation(
    trace_id: str,
    messages: list[ChatMessage],
    temperature: float,
    max_tokens: int | None,
    fast_content: str,
    shadow_spec: ModelSpec,
    provider: BaseLLMProvider,
    embedder: EmbeddingProvider,
    ledger: TelemetryLedger | None,
) -> None:
    """Asynchronously compare fast-tier output against frontier model for quality monitoring."""
    try:
        frontier_res = await provider.complete(
            model=shadow_spec.model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        emb_fast = await embedder.embed(fast_content)
        emb_frontier = await embedder.embed(frontier_res.content)
        agreement = round(float(np.dot(emb_fast, emb_frontier)), 4)

        SHADOW_EVALS_TOTAL.inc()
        SHADOW_AGREEMENT_SCORE.observe(max(0.0, min(1.0, agreement)))

        if ledger is not None:
            await ledger.record_shadow_comparison(
                trace_id=trace_id,
                frontier_model=shadow_spec.model_id,
                agreement_score=agreement,
            )
    except Exception as exc:
        logger.debug("shadow_eval_skipped", trace_id=trace_id, error=str(exc))
