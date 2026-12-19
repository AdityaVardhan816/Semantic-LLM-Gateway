from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass, field
from typing import Any

import structlog
from opentelemetry import trace

from gateway.cache.semantic_cache import CacheLookupResult, SemanticCache
from gateway.config import Settings
from gateway.metrics import (
    COST_SAVED_USD_TOTAL,
    COST_USD_TOTAL,
    PROVIDER_FAILOVERS_TOTAL,
    QUOTA_REJECTIONS_TOTAL,
    RATE_LIMIT_REJECTIONS_TOTAL,
    REQUEST_DURATION_SECONDS,
    REQUESTS_TOTAL,
    SINGLEFLIGHT_COALESCED_TOTAL,
    STAGE_DURATION_SECONDS,
    TOKENS_TOTAL,
    TTFT_SECONDS,
)
from gateway.providers.base import (
    BaseLLMProvider,
    ProviderCompletion,
    ProviderError,
    estimate_token_count,
)
from gateway.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError
from gateway.resilience.quota_manager import (
    QuotaExceededError,
    QuotaReservation,
    TenantBudgetAndTPMLimiter,
)
from gateway.resilience.rate_limiter import DistributedTokenBucketLimiter, RateLimitDecision
from gateway.resilience.retry import retry_with_backoff
from gateway.resilience.singleflight import SingleflightGroup, StreamingSingleflightGroup
from gateway.routing.router import ModelRouter, ModelSpec, RoutingDecision
from gateway.routing.shadow import run_shadow_evaluation
from gateway.schemas import (
    ChatChoice,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChoiceMessage,
    GatewayTelemetry,
    StreamChoice,
    StreamDelta,
    UsageStats,
)
from gateway.security.pii_guard import GuardResult, inspect_and_sanitize_messages
from gateway.security.prompt_injection import InjectionAssessment, evaluate_prompt_injection
from gateway.telemetry.ledger import TelemetryLedger
from gateway.telemetry.tracing import RequestSpanCollector

logger = structlog.get_logger(__name__)


class RateLimitExceededError(RuntimeError):
    def __init__(self, decision: RateLimitDecision) -> None:
        self.decision = decision
        super().__init__(f"Rate limit exceeded. Retry after {decision.retry_after_sec:.2f}s")


class UpstreamUnavailableError(RuntimeError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__(f"All upstream model candidates failed: {'; '.join(errors)}")


@dataclass
class PreparedExecution:
    request_id: str
    trace_id: str
    tenant_id: str
    prompt_preview: str
    rate_decision: RateLimitDecision
    quota_reservation: QuotaReservation
    guard: GuardResult
    injection: InjectionAssessment
    cache_result: CacheLookupResult
    routing: RoutingDecision
    bypass_cache: bool
    spans: RequestSpanCollector
    flight_key: str
    extra_spans: dict[str, float] = field(default_factory=dict)


@dataclass
class _LeaderUpstreamOutcome:
    completion: ProviderCompletion
    chosen_spec: ModelSpec
    actual_cost_usd: float
    baseline_cost_usd: float
    failover_used: bool


class GatewayService:
    """Orchestrator integrating guards, quotas, HNSW cache, Singleflight, ML router & OTel."""

    def __init__(
        self,
        settings: Settings,
        cache: SemanticCache,
        router: ModelRouter,
        limiter: DistributedTokenBucketLimiter,
        quota_limiter: TenantBudgetAndTPMLimiter,
        providers: dict[str, BaseLLMProvider],
        circuit_breakers: dict[str, CircuitBreaker],
        tracer: trace.Tracer,
        ledger: TelemetryLedger | None = None,
    ) -> None:
        self.settings = settings
        self.cache = cache
        self.router = router
        self.limiter = limiter
        self.quota_limiter = quota_limiter
        self.providers = providers
        self.circuit_breakers = circuit_breakers
        self.tracer = tracer
        self.ledger = ledger

        self._singleflight: SingleflightGroup[_LeaderUpstreamOutcome] = SingleflightGroup()
        self._stream_singleflight = StreamingSingleflightGroup()
        self._bg_tasks: set[asyncio.Task[None]] = set()

    async def shutdown(self) -> None:
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)

    def _spawn_bg(self, coro: Coroutine[Any, Any, None]) -> None:
        task: asyncio.Task[None] = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def prepare(
        self,
        request: ChatCompletionRequest,
        tenant_id: str,
        bypass_cache: bool = False,
        request_id: str | None = None,
    ) -> PreparedExecution:
        req_id = request_id or f"req-{uuid.uuid4().hex[:16]}"
        spans = RequestSpanCollector(tracer=self.tracer)

        # 1. Distributed RPM + TPM/Daily-USD Budget pre-flight reservation
        with spans.stage("rate_and_quota"):
            rate_decision = await self.limiter.check_and_consume(tenant_id, tokens_requested=1.0)
            if not rate_decision.allowed:
                RATE_LIMIT_REJECTIONS_TOTAL.labels(tenant_id=tenant_id).inc()
                raise RateLimitExceededError(rate_decision)

            est_prompt_tokens = estimate_token_count(" ".join(m.content for m in request.messages))
            est_total_tokens = est_prompt_tokens + (request.max_tokens or 256)
            est_max_usd = self.router.estimate_frontier_baseline_cost(
                est_prompt_tokens, request.max_tokens or 256
            )
            quota_res = await self.quota_limiter.reserve(
                tenant_id=tenant_id,
                estimated_tokens=est_total_tokens,
                estimated_max_usd=est_max_usd,
            )
            if not quota_res.allowed:
                QUOTA_REJECTIONS_TOTAL.labels(
                    tenant_id=tenant_id, quota_type=quota_res.reason
                ).inc()
                raise QuotaExceededError(quota_res)

        # 2. Security Guardrails (Prompt Injection + PII/High-Entropy Secret Scanner)
        try:
            with spans.stage("security_guards"):
                injection = evaluate_prompt_injection(
                    request.messages,
                    mode=self.settings.injection_guard_mode,
                    block_threshold=self.settings.injection_block_threshold,
                )
                guard = inspect_and_sanitize_messages(
                    request.messages,
                    mode=self.settings.pii_guard_mode,
                    entropy_threshold=self.settings.entropy_secret_threshold,
                )
        except Exception:
            await self.quota_limiter.reconcile(
                tenant_id=tenant_id,
                reserved_tokens=quota_res.reserved_tokens,
                actual_tokens=0,
                reserved_usd=quota_res.reserved_usd,
                actual_usd=0.0,
            )
            raise

        # 3. Calibrated ML Routing
        sanitized_req = request.model_copy(update={"messages": guard.messages})
        with spans.stage("ml_router"):
            routing = self.router.route(
                sanitized_req, default_policy=self.settings.default_routing_policy
            )
        STAGE_DURATION_SECONDS.labels(stage="ml_router").observe(
            spans.spans_ms.get("ml_router", 0.0) / 1000.0
        )

        # 4. Two-Tier Cache Lookup scoped to the routed target model so switching policy works!
        cache_result = await self.cache.lookup(
            messages=guard.messages,
            temperature=request.temperature,
            requested_model=request.model,
            bypass=bypass_cache,
            resolved_model_scope=routing.primary.model_id,
        )
        for k, v in cache_result.stage_timings_ms.items():
            spans.spans_ms[k] = v

        raw_user_preview = next(
            (m.content for m in reversed(guard.messages) if m.role == "user"),
            guard.messages[-1].content,
        )
        flight_key = self.cache.build_flight_key(guard.messages, routing.primary.model_id)
        trace_id = spans.trace_id_hex or uuid.uuid4().hex

        return PreparedExecution(
            request_id=req_id,
            trace_id=trace_id,
            tenant_id=tenant_id,
            prompt_preview=" ".join(raw_user_preview.split())[:220],
            rate_decision=rate_decision,
            quota_reservation=quota_res,
            guard=guard,
            injection=injection,
            cache_result=cache_result,
            routing=routing,
            bypass_cache=bypass_cache,
            spans=spans,
            flight_key=flight_key,
        )

    def _telemetry_headers(
        self, telemetry: GatewayTelemetry, rate_decision: RateLimitDecision
    ) -> dict[str, str]:
        headers = {
            "X-Request-ID": telemetry.request_id,
            "X-Trace-ID": telemetry.trace_id,
            "X-Gateway-Cache": telemetry.cache_status,
            "X-Gateway-Coalesced": str(telemetry.singleflight_coalesced).lower(),
            "X-Gateway-Provider": telemetry.provider,
            "X-Gateway-Model-Tier": telemetry.model_tier,
            "X-Gateway-Router-Backend": telemetry.router_backend,
            "X-Gateway-Complexity": str(telemetry.complexity_score),
            "X-Gateway-Cost-USD": f"{telemetry.actual_cost_usd:.8f}",
            "X-Gateway-Cost-Saved-USD": f"{telemetry.cost_saved_usd:.8f}",
            "X-Gateway-Latency-Ms": str(telemetry.latency_ms),
            "X-RateLimit-Limit": str(rate_decision.limit_capacity),
            "X-RateLimit-Remaining": f"{rate_decision.remaining_tokens:.2f}",
        }
        if telemetry.similarity is not None:
            headers["X-Gateway-Cache-Similarity"] = str(telemetry.similarity)
        if telemetry.anti_poison_rejected_reason:
            headers["X-Gateway-Anti-Poison-Rejected"] = telemetry.anti_poison_rejected_reason
        return headers

    async def _persist_trace_async(
        self,
        prep: PreparedExecution,
        telemetry: GatewayTelemetry,
        model_id: str,
    ) -> None:
        if self.ledger is None:
            return
        try:
            await self.ledger.record_trace(
                trace_id=telemetry.trace_id,
                request_id=telemetry.request_id,
                tenant_id=prep.tenant_id,
                prompt_preview=prep.prompt_preview,
                cache_status=telemetry.cache_status,
                singleflight_coalesced=telemetry.singleflight_coalesced,
                anti_poison_rejected_reason=telemetry.anti_poison_rejected_reason,
                provider=telemetry.provider,
                model=model_id,
                model_tier=telemetry.model_tier,
                router_backend=telemetry.router_backend,
                complexity_score=telemetry.complexity_score,
                latency_ms=telemetry.latency_ms,
                actual_cost_usd=telemetry.actual_cost_usd,
                baseline_cost_usd=telemetry.baseline_cost_usd,
                cost_saved_usd=telemetry.cost_saved_usd,
                pii_redacted=telemetry.pii_redacted,
                injection_score=telemetry.injection_score,
                spans_ms=telemetry.spans_ms,
            )
        except Exception as exc:
            logger.debug("trace_ledger_write_failed", error=str(exc))

    async def _build_cache_response(
        self,
        prep: PreparedExecution,
        t0: float,
    ) -> tuple[ChatCompletionResponse, dict[str, str]]:
        entry = prep.cache_result.entry
        assert entry is not None

        # Cache hit costs $0 and consumes 0 upstream tokens -> full quota refund
        await self.quota_limiter.reconcile(
            tenant_id=prep.tenant_id,
            reserved_tokens=prep.quota_reservation.reserved_tokens,
            actual_tokens=0,
            reserved_usd=prep.quota_reservation.reserved_usd,
            actual_usd=0.0,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        baseline_cost = self.router.estimate_frontier_baseline_cost(
            entry.prompt_tokens, entry.completion_tokens
        )
        cost_saved = baseline_cost

        REQUEST_DURATION_SECONDS.labels(
            cache_status=prep.cache_result.status, tier="cache"
        ).observe(latency_ms / 1000.0)
        COST_SAVED_USD_TOTAL.labels(mechanism="cache").inc(cost_saved)
        REQUESTS_TOTAL.labels(
            provider=entry.provider,
            model=entry.model,
            tier="cache",
            cache_status=prep.cache_result.status,
            status_code="200",
        ).inc()

        telemetry = GatewayTelemetry(
            request_id=prep.request_id,
            trace_id=prep.trace_id,
            cache_status=prep.cache_result.status,
            similarity=prep.cache_result.similarity,
            anti_poison_rejected_reason=prep.cache_result.anti_poison_rejected_reason,
            singleflight_coalesced=False,
            provider=entry.provider,
            model_tier="cache",
            router_backend=prep.routing.complexity.backend,
            complexity_score=prep.routing.complexity.score,
            actual_cost_usd=0.0,
            baseline_cost_usd=baseline_cost,
            cost_saved_usd=cost_saved,
            latency_ms=latency_ms,
            pii_redacted=prep.guard.redacted_count,
            injection_score=prep.injection.score,
            spans_ms=prep.spans.spans_ms,
        )
        response = ChatCompletionResponse(
            model=entry.model,
            choices=[ChatChoice(message=ChoiceMessage(content=entry.response_content))],
            usage=UsageStats(
                prompt_tokens=entry.prompt_tokens,
                completion_tokens=entry.completion_tokens,
                total_tokens=entry.prompt_tokens + entry.completion_tokens,
            ),
            gateway=telemetry,
        )
        self._spawn_bg(self._persist_trace_async(prep, telemetry, entry.model))
        headers = self._telemetry_headers(telemetry, prep.rate_decision)
        return response, headers

    async def _invoke_with_resilience(
        self,
        spec: ModelSpec,
        request: ChatCompletionRequest,
        prep: PreparedExecution,
    ) -> ProviderCompletion:
        provider = self.providers.get(spec.provider)
        if provider is None:
            raise ProviderError(spec.provider, "Provider not registered", 500, retryable=False)

        cb = self.circuit_breakers[spec.provider]
        if not await cb.allow_request():
            raise CircuitBreakerOpenError(spec.provider, cb.remaining_open_seconds())

        async def _call() -> ProviderCompletion:
            return await provider.complete(
                model=spec.model_id,
                messages=prep.guard.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )

        try:
            completion = await retry_with_backoff(
                _call,
                is_retryable=lambda e: isinstance(e, ProviderError) and e.retryable,
                max_retries=self.settings.max_retries,
                base_delay_sec=0.05,
                max_delay_sec=0.5,
            )
            await cb.record_success()
            return completion
        except Exception:
            await cb.record_failure()
            raise

    async def _execute_upstream_failover(
        self,
        request: ChatCompletionRequest,
        prep: PreparedExecution,
    ) -> _LeaderUpstreamOutcome:
        candidates = [prep.routing.primary, *prep.routing.fallbacks]
        errors: list[str] = []
        completion: ProviderCompletion | None = None
        chosen_spec: ModelSpec | None = None
        failover_used = False

        for idx, spec in enumerate(candidates):
            try:
                completion = await self._invoke_with_resilience(spec, request, prep)
                chosen_spec = spec
                if idx > 0:
                    failover_used = True
                    PROVIDER_FAILOVERS_TOTAL.labels(
                        from_provider=candidates[0].provider,
                        to_provider=spec.provider,
                    ).inc()
                break
            except (ProviderError, CircuitBreakerOpenError) as exc:
                errors.append(str(exc))
                logger.warning(
                    "upstream_candidate_failed",
                    request_id=prep.request_id,
                    provider=spec.provider,
                    model=spec.model_id,
                    error=str(exc),
                )

        if completion is None or chosen_spec is None:
            raise UpstreamUnavailableError(errors)

        actual_cost = self.router.estimate_cost_usd(
            chosen_spec.model_id, completion.prompt_tokens, completion.completion_tokens
        )
        baseline_cost = self.router.estimate_frontier_baseline_cost(
            completion.prompt_tokens, completion.completion_tokens
        )

        # Leader writes back to semantic + exact cache immediately
        if not prep.bypass_cache and request.temperature <= self.settings.cache_max_temperature:
            await self.cache.store(
                messages=prep.guard.messages,
                requested_model=request.model,
                resolved_model=chosen_spec.model_id,
                provider=chosen_spec.provider,
                response_content=completion.content,
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
                query_embedding=prep.cache_result.query_embedding,
                use_resolved_scope=True,
            )

        return _LeaderUpstreamOutcome(
            completion=completion,
            chosen_spec=chosen_spec,
            actual_cost_usd=actual_cost,
            baseline_cost_usd=baseline_cost,
            failover_used=failover_used,
        )

    async def complete(
        self,
        request: ChatCompletionRequest,
        tenant_id: str,
        bypass_cache: bool = False,
        request_id: str | None = None,
    ) -> tuple[ChatCompletionResponse, dict[str, str]]:
        t0 = time.perf_counter()
        prep = await self.prepare(
            request=request,
            tenant_id=tenant_id,
            bypass_cache=bypass_cache,
            request_id=request_id,
        )

        if prep.cache_result.entry is not None:
            return await self._build_cache_response(prep, t0)

        try:
            with prep.spans.stage("upstream_or_singleflight"):
                if (
                    self.settings.enable_singleflight
                    and not prep.bypass_cache
                    and request.temperature <= self.settings.cache_max_temperature
                ):
                    outcome, coalesced = await self._singleflight.do(
                        prep.flight_key,
                        lambda: self._execute_upstream_failover(request, prep),
                    )
                else:
                    outcome = await self._execute_upstream_failover(request, prep)
                    coalesced = False
        except UpstreamUnavailableError:
            await self.quota_limiter.reconcile(
                tenant_id=prep.tenant_id,
                reserved_tokens=prep.quota_reservation.reserved_tokens,
                actual_tokens=0,
                reserved_usd=prep.quota_reservation.reserved_usd,
                actual_usd=0.0,
            )
            REQUESTS_TOTAL.labels(
                provider=prep.routing.primary.provider,
                model=prep.routing.primary.model_id,
                tier=prep.routing.primary.tier,
                cache_status=prep.cache_result.status,
                status_code="503",
            ).inc()
            raise

        completion = outcome.completion
        chosen_spec = outcome.chosen_spec
        total_tokens = completion.prompt_tokens + completion.completion_tokens

        if coalesced:
            SINGLEFLIGHT_COALESCED_TOTAL.inc()
            actual_cost = 0.0
            cost_saved = outcome.baseline_cost_usd
            cache_status: str = "COALESCED"
            COST_SAVED_USD_TOTAL.labels(mechanism="singleflight").inc(cost_saved)
            await self.quota_limiter.reconcile(
                tenant_id=prep.tenant_id,
                reserved_tokens=prep.quota_reservation.reserved_tokens,
                actual_tokens=0,
                reserved_usd=prep.quota_reservation.reserved_usd,
                actual_usd=0.0,
            )
        else:
            actual_cost = outcome.actual_cost_usd
            cost_saved = round(max(0.0, outcome.baseline_cost_usd - actual_cost), 8)
            cache_status = prep.cache_result.status
            await self.quota_limiter.reconcile(
                tenant_id=prep.tenant_id,
                reserved_tokens=prep.quota_reservation.reserved_tokens,
                actual_tokens=total_tokens,
                reserved_usd=prep.quota_reservation.reserved_usd,
                actual_usd=actual_cost,
            )
            TOKENS_TOTAL.labels(
                provider=chosen_spec.provider, model=chosen_spec.model_id, token_type="prompt"
            ).inc(completion.prompt_tokens)
            TOKENS_TOTAL.labels(
                provider=chosen_spec.provider, model=chosen_spec.model_id, token_type="completion"
            ).inc(completion.completion_tokens)
            COST_USD_TOTAL.labels(
                provider=chosen_spec.provider, model=chosen_spec.model_id
            ).inc(actual_cost)
            if cost_saved > 0:
                COST_SAVED_USD_TOTAL.labels(mechanism="routing").inc(cost_saved)

            # Trigger non-blocking background shadow eval if adaptive or sampled
            shadow_spec = prep.routing.shadow_candidate
            if (
                shadow_spec is None
                and chosen_spec.tier == "fast"
                and self.settings.shadow_eval_sample_rate > 0
                and random.random() < self.settings.shadow_eval_sample_rate
            ):
                shadow_spec = self.router.catalog.get(self.router.default_frontier_model)

            if shadow_spec is not None and shadow_spec.provider in self.providers:
                self._spawn_bg(
                    run_shadow_evaluation(
                        trace_id=prep.trace_id,
                        messages=prep.guard.messages,
                        temperature=request.temperature,
                        max_tokens=request.max_tokens,
                        fast_content=completion.content,
                        shadow_spec=shadow_spec,
                        provider=self.providers[shadow_spec.provider],
                        embedder=self.cache._embedder,
                        ledger=self.ledger,
                    )
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        REQUEST_DURATION_SECONDS.labels(
            cache_status=cache_status, tier=chosen_spec.tier
        ).observe(latency_ms / 1000.0)
        TTFT_SECONDS.labels(provider=chosen_spec.provider, tier=chosen_spec.tier).observe(
            completion.ttft_ms / 1000.0
        )
        REQUESTS_TOTAL.labels(
            provider=chosen_spec.provider,
            model=chosen_spec.model_id,
            tier=chosen_spec.tier,
            cache_status=cache_status,
            status_code="200",
        ).inc()

        telemetry = GatewayTelemetry(
            request_id=prep.request_id,
            trace_id=prep.trace_id,
            cache_status=cache_status,  # type: ignore[arg-type]
            similarity=prep.cache_result.similarity,
            anti_poison_rejected_reason=prep.cache_result.anti_poison_rejected_reason,
            singleflight_coalesced=coalesced,
            provider=chosen_spec.provider,
            model_tier=chosen_spec.tier,
            router_backend=prep.routing.complexity.backend,
            complexity_score=prep.routing.complexity.score,
            actual_cost_usd=actual_cost,
            baseline_cost_usd=outcome.baseline_cost_usd,
            cost_saved_usd=cost_saved,
            latency_ms=latency_ms,
            pii_redacted=prep.guard.redacted_count,
            injection_score=prep.injection.score,
            spans_ms=prep.spans.spans_ms,
        )
        response = ChatCompletionResponse(
            model=chosen_spec.model_id,
            choices=[ChatChoice(message=ChoiceMessage(content=completion.content))],
            usage=UsageStats(
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=completion.completion_tokens,
                total_tokens=total_tokens,
            ),
            gateway=telemetry,
        )
        self._spawn_bg(self._persist_trace_async(prep, telemetry, chosen_spec.model_id))
        headers = self._telemetry_headers(telemetry, prep.rate_decision)
        headers["X-Gateway-Model"] = chosen_spec.model_id
        return response, headers

    async def stream_complete(
        self,
        request: ChatCompletionRequest,
        tenant_id: str,
        bypass_cache: bool = False,
        request_id: str | None = None,
    ) -> tuple[AsyncIterator[str], dict[str, str]]:
        """Stream SSE chunks from cache hit or Singleflight-coalesced upstream failover."""
        t0 = time.perf_counter()
        prep = await self.prepare(
            request=request,
            tenant_id=tenant_id,
            bypass_cache=bypass_cache,
            request_id=request_id,
        )

        if prep.cache_result.entry is not None:
            cached_resp, headers = await self._build_cache_response(prep, t0)

            async def cached_sse() -> AsyncIterator[str]:
                cid = cached_resp.id
                created = cached_resp.created
                text = cached_resp.choices[0].message.content
                words = text.split(" ")
                for i, w in enumerate(words):
                    tok = w if i == 0 else f" {w}"
                    chunk = ChatCompletionChunk(
                        id=cid,
                        created=created,
                        model=cached_resp.model,
                        choices=[StreamChoice(delta=StreamDelta(content=tok))],
                    )
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                end_chunk = ChatCompletionChunk(
                    id=cid,
                    created=created,
                    model=cached_resp.model,
                    choices=[StreamChoice(delta=StreamDelta(), finish_reason="stop")],
                )
                yield f"data: {end_chunk.model_dump_json(exclude_none=True)}\n\n"
                yield "data: [DONE]\n\n"

            return cached_sse(), headers

        use_sf = (
            self.settings.enable_singleflight
            and not prep.bypass_cache
            and request.temperature <= self.settings.cache_max_temperature
        )
        stream_key = f"stream:{prep.flight_key}"
        if use_sf:
            flight, is_leader, follower_q = await self._stream_singleflight.acquire(stream_key)
        else:
            flight, is_leader, follower_q = None, True, None

        if not is_leader and follower_q is not None:
            SINGLEFLIGHT_COALESCED_TOTAL.inc()
            await self.quota_limiter.reconcile(
                tenant_id=prep.tenant_id,
                reserved_tokens=prep.quota_reservation.reserved_tokens,
                actual_tokens=0,
                reserved_usd=prep.quota_reservation.reserved_usd,
                actual_usd=0.0,
            )
            headers = {
                "X-Request-ID": prep.request_id,
                "X-Trace-ID": prep.trace_id,
                "X-Gateway-Cache": "COALESCED",
                "X-Gateway-Coalesced": "true",
                "X-Gateway-Model-Tier": prep.routing.primary.tier,
            }

            async def follower_sse() -> AsyncIterator[str]:
                while True:
                    item = await follower_q.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        yield f"data: {json.dumps({'error': str(item)})}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    yield item

            return follower_sse(), headers

        candidates = [prep.routing.primary, *prep.routing.fallbacks]
        headers = {
            "X-Request-ID": prep.request_id,
            "X-Trace-ID": prep.trace_id,
            "X-Gateway-Cache": prep.cache_result.status,
            "X-Gateway-Coalesced": "false",
            "X-Gateway-Model": prep.routing.primary.model_id,
            "X-Gateway-Provider": prep.routing.primary.provider,
            "X-Gateway-Model-Tier": prep.routing.primary.tier,
            "X-Gateway-Router-Backend": prep.routing.complexity.backend,
            "X-Gateway-Complexity": str(prep.routing.complexity.score),
            "X-RateLimit-Limit": str(prep.rate_decision.limit_capacity),
            "X-RateLimit-Remaining": f"{prep.rate_decision.remaining_tokens:.2f}",
        }
        if prep.cache_result.anti_poison_rejected_reason:
            headers["X-Gateway-Anti-Poison-Rejected"] = prep.cache_result.anti_poison_rejected_reason

        async def leader_sse() -> AsyncIterator[str]:
            cid = f"chatcmpl-{uuid.uuid4().hex[:20]}"
            created = int(time.time())
            errors: list[str] = []
            stream_err: Exception | None = None

            async def emit(frame: str) -> str:
                if flight is not None:
                    await self._stream_singleflight.publish_chunk(flight, frame)
                return frame

            try:
                for idx, spec in enumerate(candidates):
                    provider = self.providers.get(spec.provider)
                    cb = self.circuit_breakers.get(spec.provider)
                    if provider is None or cb is None:
                        continue
                    if not await cb.allow_request():
                        errors.append(f"circuit_open:{spec.provider}")
                        continue

                    collected: list[str] = []
                    prompt_tok = 0
                    completion_tok = 0
                    first_token_seen = False

                    try:
                        async for ev in provider.stream(
                            model=spec.model_id,
                            messages=prep.guard.messages,
                            temperature=request.temperature,
                            max_tokens=request.max_tokens,
                        ):
                            if not first_token_seen and ev.delta_text:
                                first_token_seen = True
                                TTFT_SECONDS.labels(
                                    provider=spec.provider, tier=spec.tier
                                ).observe(time.perf_counter() - t0)
                            if ev.delta_text:
                                collected.append(ev.delta_text)
                                chunk = ChatCompletionChunk(
                                    id=cid,
                                    created=created,
                                    model=spec.model_id,
                                    choices=[
                                        StreamChoice(delta=StreamDelta(content=ev.delta_text))
                                    ],
                                )
                                yield await emit(f"data: {chunk.model_dump_json(exclude_none=True)}\n\n")
                            if ev.finish_reason:
                                prompt_tok = ev.prompt_tokens or 0
                                completion_tok = ev.completion_tokens or 0

                        await cb.record_success()
                        if idx > 0:
                            PROVIDER_FAILOVERS_TOTAL.labels(
                                from_provider=candidates[0].provider,
                                to_provider=spec.provider,
                            ).inc()

                        full_content = "".join(collected)
                        actual_cost = self.router.estimate_cost_usd(
                            spec.model_id, prompt_tok, completion_tok
                        )
                        await self.quota_limiter.reconcile(
                            tenant_id=prep.tenant_id,
                            reserved_tokens=prep.quota_reservation.reserved_tokens,
                            actual_tokens=prompt_tok + completion_tok,
                            reserved_usd=prep.quota_reservation.reserved_usd,
                            actual_usd=actual_cost,
                        )
                        if (
                            full_content
                            and not prep.bypass_cache
                            and request.temperature <= self.settings.cache_max_temperature
                        ):
                            await self.cache.store(
                                messages=prep.guard.messages,
                                requested_model=request.model,
                                resolved_model=spec.model_id,
                                provider=spec.provider,
                                response_content=full_content,
                                prompt_tokens=prompt_tok,
                                completion_tokens=completion_tok,
                                query_embedding=prep.cache_result.query_embedding,
                                use_resolved_scope=True,
                            )

                        baseline_cost = self.router.estimate_frontier_baseline_cost(
                            prompt_tok, completion_tok
                        )
                        cost_saved = round(max(0.0, baseline_cost - actual_cost), 8)
                        if cost_saved > 0:
                            COST_SAVED_USD_TOTAL.labels(mechanism="routing").inc(cost_saved)
                        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        prep.spans.spans_ms["upstream_stream_ms"] = round(
                            max(0.1, total_ms - sum(prep.spans.spans_ms.values())), 2
                        )
                        stream_tel = GatewayTelemetry(
                            request_id=prep.request_id,
                            trace_id=prep.trace_id,
                            cache_status=prep.cache_result.status,  # type: ignore[arg-type]
                            similarity=prep.cache_result.similarity,
                            anti_poison_rejected_reason=prep.cache_result.anti_poison_rejected_reason,
                            singleflight_coalesced=False,
                            provider=spec.provider,
                            model_tier=spec.tier,
                            router_backend=prep.routing.complexity.backend,
                            complexity_score=prep.routing.complexity.score,
                            actual_cost_usd=actual_cost,
                            baseline_cost_usd=baseline_cost,
                            cost_saved_usd=cost_saved,
                            latency_ms=total_ms,
                            pii_redacted=prep.guard.redacted_count,
                            injection_score=prep.injection.score,
                            spans_ms=prep.spans.spans_ms,
                        )
                        self._spawn_bg(self._persist_trace_async(prep, stream_tel, spec.model_id))

                        REQUESTS_TOTAL.labels(
                            provider=spec.provider,
                            model=spec.model_id,
                            tier=spec.tier,
                            cache_status=prep.cache_result.status,
                            status_code="200",
                        ).inc()
                        end_chunk = ChatCompletionChunk(
                            id=cid,
                            created=created,
                            model=spec.model_id,
                            choices=[StreamChoice(delta=StreamDelta(), finish_reason="stop")],
                        )
                        yield await emit(
                            f"data: {end_chunk.model_dump_json(exclude_none=True)}\n\n"
                        )
                        yield await emit("data: [DONE]\n\n")
                        return
                    except ProviderError as exc:
                        await cb.record_failure()
                        errors.append(str(exc))
                        if collected:
                            stream_err = exc
                            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
                            yield "data: [DONE]\n\n"
                            return

                await self.quota_limiter.reconcile(
                    tenant_id=prep.tenant_id,
                    reserved_tokens=prep.quota_reservation.reserved_tokens,
                    actual_tokens=0,
                    reserved_usd=prep.quota_reservation.reserved_usd,
                    actual_usd=0.0,
                )
                stream_err = UpstreamUnavailableError(errors)
                yield f"data: {json.dumps({'error': 'All upstreams failed', 'details': errors})}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if flight is not None:
                    await self._stream_singleflight.finish(stream_key, flight, error=stream_err)

        return leader_sse(), headers
