from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import fakeredis.aioredis
import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI

from gateway.api.middleware import RequestContextMiddleware
from gateway.api.routes import router
from gateway.cache.embeddings import build_embedder
from gateway.cache.semantic_cache import SemanticCache
from gateway.cache.vector_store import (
    InMemoryVectorCacheStore,
    PgVectorCacheStore,
    USearchVectorCacheStore,
    VectorCacheStore,
)
from gateway.config import Settings, get_settings
from gateway.logging_setup import configure_logging
from gateway.providers.registry import build_model_catalog, build_providers
from gateway.resilience.circuit_breaker import CircuitBreaker
from gateway.resilience.quota_manager import TenantBudgetAndTPMLimiter
from gateway.resilience.rate_limiter import DistributedTokenBucketLimiter
from gateway.routing.complexity import HybridMLComplexityScorer
from gateway.routing.router import ModelRouter
from gateway.service import GatewayService
from gateway.telemetry.ledger import TelemetryLedger
from gateway.telemetry.tracing import configure_tracing


def _create_redis_client(settings: Settings) -> Any:
    if settings.gateway_env == "production" or settings.use_external_redis:
        return aioredis.from_url(settings.redis_url, decode_responses=True)
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


def create_app(
    settings_override: Settings | None = None,
    http_client_override: httpx.AsyncClient | None = None,
    redis_override: Any | None = None,
) -> FastAPI:
    """Create configured FastAPI application for the Semantic LLM Gateway."""
    settings = settings_override or get_settings()
    configure_logging(settings.log_level)
    tracer = configure_tracing(
        service_name=settings.otel_service_name,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_client = http_client_override is None
        client = http_client_override or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50)
        )
        redis_client = redis_override if redis_override is not None else _create_redis_client(settings)

        vector_store: VectorCacheStore
        if settings.use_pgvector or settings.vector_store_backend == "pgvector" or settings.gateway_env == "production":
            pg_store = PgVectorCacheStore(settings.postgres_dsn, settings.embedding_dim)
            await pg_store.initialize()
            vector_store = pg_store
        elif settings.vector_store_backend == "usearch":
            vector_store = USearchVectorCacheStore(
                embedding_dim=settings.embedding_dim,
                max_entries=settings.cache_max_entries,
            )
        else:
            vector_store = InMemoryVectorCacheStore(max_entries=settings.cache_max_entries)

        embedder = build_embedder(
            backend=settings.embedding_backend,
            model_name=settings.embedding_model,
            dimension=settings.embedding_dim,
        )
        cache = SemanticCache(
            redis_client=redis_client,
            vector_store=vector_store,
            embedder=embedder,
            similarity_threshold=settings.semantic_similarity_threshold,
            ttl_seconds=settings.cache_ttl_seconds,
            max_temperature=settings.cache_max_temperature,
            enable_anti_poison_guard=settings.enable_anti_poison_guard,
        )

        catalog = build_model_catalog(settings)
        fast_default = "gpt-4o-mini" if "gpt-4o-mini" in catalog else "mock-fast-8b"
        frontier_default = "gpt-4o" if "gpt-4o" in catalog else "mock-frontier-70b"

        scorer = HybridMLComplexityScorer(artifact_path=settings.router_artifact_path)
        model_router = ModelRouter(
            catalog=catalog,
            default_fast_model=fast_default,
            default_frontier_model=frontier_default,
            complexity_threshold=settings.complexity_threshold,
            scorer=scorer,
            router_mode=settings.router_mode,
        )
        providers = build_providers(settings, client)
        circuit_breakers = {
            name: CircuitBreaker(
                provider_name=name,
                failure_threshold=settings.cb_failure_threshold,
                recovery_timeout_sec=settings.cb_recovery_timeout_sec,
            )
            for name in providers
        }
        limiter = DistributedTokenBucketLimiter(
            redis_client=redis_client,
            capacity=settings.rate_limit_capacity,
            refill_per_sec=settings.rate_limit_refill_per_sec,
        )
        quota_limiter = TenantBudgetAndTPMLimiter(
            redis_client=redis_client,
            tpm_limit=settings.tpm_limit_per_min,
            daily_usd_budget=settings.daily_usd_budget,
        )

        ledger = TelemetryLedger(settings.telemetry_db_url)
        await ledger.initialize()

        svc = GatewayService(
            settings=settings,
            cache=cache,
            router=model_router,
            limiter=limiter,
            quota_limiter=quota_limiter,
            providers=providers,
            circuit_breakers=circuit_breakers,
            tracer=tracer,
            ledger=ledger,
        )
        app.state.redis_client = redis_client
        app.state.gateway_service = svc

        try:
            yield
        finally:
            await svc.shutdown()
            await ledger.close()
            if owns_client:
                await client.aclose()
            if redis_override is None and hasattr(redis_client, "aclose"):
                await redis_client.aclose()

    app = FastAPI(
        title="Semantic LLM Gateway",
        description="HNSW semantic caching, anti-poisoning guard, Singleflight coalescing, calibrated ML router & OTel control plane.",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    app.include_router(router)
    return app


app = create_app()
