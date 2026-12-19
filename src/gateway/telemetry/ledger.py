from __future__ import annotations

import json
import time
from typing import Any

from sqlalchemy import Boolean, Float, Integer, String, Text, desc, select, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class TelemetryBase(DeclarativeBase):
    pass


class RequestTraceRecord(TelemetryBase):
    __tablename__ = "request_traces"

    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    created_at: Mapped[float] = mapped_column(Float, index=True, nullable=False, default=time.time)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    prompt_preview: Mapped[str] = mapped_column(String(240), nullable=False)
    cache_status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    singleflight_coalesced: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    anti_poison_rejected_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    model_tier: Mapped[str] = mapped_column(String(32), nullable=False)
    router_backend: Mapped[str] = mapped_column(String(64), nullable=False, default="heuristic")
    complexity_score: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    actual_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    cost_saved_usd: Mapped[float] = mapped_column(Float, nullable=False)
    pii_redacted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    injection_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    spans_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    shadow_frontier_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    shadow_agreement_score: Mapped[float | None] = mapped_column(Float, nullable=True)


class TelemetryLedger:
    """Async persistent ledger storing OTel waterfall traces and shadow evaluations."""

    def __init__(self, database_url: str) -> None:
        is_sqlite = database_url.startswith("sqlite")
        kwargs: dict[str, Any] = {"echo": False}
        if not is_sqlite:
            kwargs["pool_size"] = 10
            kwargs["max_overflow"] = 20
        self._engine: AsyncEngine = create_async_engine(database_url, **kwargs)
        self._sf: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self._engine, expire_on_commit=False, class_=AsyncSession
        )

    async def initialize(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(TelemetryBase.metadata.create_all)

    async def close(self) -> None:
        await self._engine.dispose()

    async def record_trace(
        self,
        *,
        trace_id: str,
        request_id: str,
        tenant_id: str,
        prompt_preview: str,
        cache_status: str,
        singleflight_coalesced: bool,
        anti_poison_rejected_reason: str | None,
        provider: str,
        model: str,
        model_tier: str,
        router_backend: str,
        complexity_score: float,
        latency_ms: float,
        actual_cost_usd: float,
        baseline_cost_usd: float,
        cost_saved_usd: float,
        pii_redacted: int,
        injection_score: float,
        spans_ms: dict[str, float],
    ) -> None:
        row = RequestTraceRecord(
            trace_id=trace_id,
            request_id=request_id,
            created_at=time.time(),
            tenant_id=tenant_id,
            prompt_preview=prompt_preview[:240],
            cache_status=cache_status,
            singleflight_coalesced=singleflight_coalesced,
            anti_poison_rejected_reason=anti_poison_rejected_reason,
            provider=provider,
            model=model,
            model_tier=model_tier,
            router_backend=router_backend,
            complexity_score=complexity_score,
            latency_ms=latency_ms,
            actual_cost_usd=actual_cost_usd,
            baseline_cost_usd=baseline_cost_usd,
            cost_saved_usd=cost_saved_usd,
            pii_redacted=pii_redacted,
            injection_score=injection_score,
            spans_json=json.dumps(spans_ms),
        )
        async with self._sf() as session, session.begin():
            session.add(row)

    async def record_shadow_comparison(
        self,
        trace_id: str,
        frontier_model: str,
        agreement_score: float,
    ) -> None:
        async with self._sf() as session, session.begin():
            await session.execute(
                update(RequestTraceRecord)
                .where(RequestTraceRecord.trace_id == trace_id)
                .values(
                    shadow_frontier_model=frontier_model,
                    shadow_agreement_score=agreement_score,
                )
            )

    async def recent_traces(self, limit: int = 40) -> list[dict[str, Any]]:
        async with self._sf() as session:
            rows = (
                await session.scalars(
                    select(RequestTraceRecord)
                    .order_by(desc(RequestTraceRecord.created_at))
                    .limit(limit)
                )
            ).all()
        return [
            {
                "trace_id": r.trace_id,
                "request_id": r.request_id,
                "created_at": r.created_at,
                "tenant_id": r.tenant_id,
                "prompt_preview": r.prompt_preview,
                "cache_status": r.cache_status,
                "singleflight_coalesced": r.singleflight_coalesced,
                "anti_poison_rejected_reason": r.anti_poison_rejected_reason,
                "provider": r.provider,
                "model": r.model,
                "model_tier": r.model_tier,
                "router_backend": r.router_backend,
                "complexity_score": r.complexity_score,
                "latency_ms": r.latency_ms,
                "actual_cost_usd": r.actual_cost_usd,
                "baseline_cost_usd": r.baseline_cost_usd,
                "cost_saved_usd": r.cost_saved_usd,
                "pii_redacted": r.pii_redacted,
                "injection_score": r.injection_score,
                "spans_ms": json.loads(r.spans_json),
                "shadow_frontier_model": r.shadow_frontier_model,
                "shadow_agreement_score": r.shadow_agreement_score,
            }
            for r in rows
        ]

    async def summary_and_pareto(self) -> dict[str, Any]:
        async with self._sf() as session:
            rows = (await session.scalars(select(RequestTraceRecord))).all()

        total = len(rows)
        if total == 0:
            return {
                "total_requests": 0,
                "cache_hit_rate_pct": 0.0,
                "exact_hits": 0,
                "semantic_hits": 0,
                "coalesced_requests": 0,
                "anti_poison_prevented": 0,
                "total_actual_cost_usd": 0.0,
                "total_baseline_cost_usd": 0.0,
                "cost_savings_pct": 0.0,
                "avg_latency_ms": 0.0,
                "shadow_eval_count": 0,
                "avg_shadow_agreement": None,
                "pareto_replay": [],
            }

        exact_hits = sum(1 for r in rows if r.cache_status == "EXACT_HIT")
        semantic_hits = sum(1 for r in rows if r.cache_status == "SEMANTIC_HIT")
        coalesced = sum(1 for r in rows if r.singleflight_coalesced)
        anti_poison = sum(1 for r in rows if r.anti_poison_rejected_reason is not None)
        actual_cost = sum(r.actual_cost_usd for r in rows)
        baseline_cost = sum(r.baseline_cost_usd for r in rows)
        shadow_scores = [
            r.shadow_agreement_score for r in rows if r.shadow_agreement_score is not None
        ]

        # Counterfactual replay across complexity thresholds
        pareto_replay = []
        for thr in (0.25, 0.35, 0.48, 0.60, 0.75):
            esc_count = sum(1 for r in rows if r.complexity_score >= thr)
            est_fast_cost = sum(
                0.0 if r.cache_status in ("EXACT_HIT", "SEMANTIC_HIT", "COALESCED") else (
                    r.baseline_cost_usd if r.complexity_score >= thr else r.baseline_cost_usd * 0.06
                )
                for r in rows
            )
            sav = ((baseline_cost - est_fast_cost) / baseline_cost * 100.0) if baseline_cost else 0.0
            pareto_replay.append(
                {
                    "threshold": thr,
                    "frontier_escalation_pct": round((esc_count / total) * 100.0, 2),
                    "projected_cost_savings_pct": round(max(0.0, sav), 2),
                }
            )

        return {
            "total_requests": total,
            "cache_hit_rate_pct": round(((exact_hits + semantic_hits) / total) * 100.0, 2),
            "exact_hits": exact_hits,
            "semantic_hits": semantic_hits,
            "coalesced_requests": coalesced,
            "anti_poison_prevented": anti_poison,
            "total_actual_cost_usd": round(actual_cost, 6),
            "total_baseline_cost_usd": round(baseline_cost, 6),
            "cost_savings_pct": round(
                ((baseline_cost - actual_cost) / baseline_cost * 100.0) if baseline_cost else 0.0, 2
            ),
            "avg_latency_ms": round(sum(r.latency_ms for r in rows) / total, 2),
            "shadow_eval_count": len(shadow_scores),
            "avg_shadow_agreement": round(sum(shadow_scores) / len(shadow_scores), 4)
            if shadow_scores
            else None,
            "pareto_replay": pareto_replay,
        }

    async def replay_threshold(self, complexity_threshold: float) -> dict[str, Any]:
        async with self._sf() as session:
            rows = (await session.scalars(select(RequestTraceRecord))).all()
        total = len(rows)
        if total == 0:
            return {"total_requests": 0, "frontier_escalation_pct": 0.0, "projected_cost_savings_pct": 0.0}
        baseline = sum(r.baseline_cost_usd for r in rows)
        esc = sum(1 for r in rows if r.complexity_score >= complexity_threshold)
        proj = sum(
            0.0 if r.cache_status in ("EXACT_HIT", "SEMANTIC_HIT", "COALESCED") else (
                r.baseline_cost_usd if r.complexity_score >= complexity_threshold else r.baseline_cost_usd * 0.06
            )
            for r in rows
        )
        return {
            "total_requests": total,
            "complexity_threshold": complexity_threshold,
            "frontier_escalation_pct": round((esc / total) * 100.0, 2),
            "projected_cost_savings_pct": round(
                ((baseline - proj) / baseline * 100.0) if baseline else 0.0, 2
            ),
        }
