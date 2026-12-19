from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from gateway.resilience.quota_manager import QuotaExceededError
from gateway.schemas import (
    ChatCompletionRequest,
    ModelCard,
    ModelsListResponse,
    PolicyReplayRequest,
)
from gateway.security.pii_guard import PIIDetectedError
from gateway.security.prompt_injection import PromptInjectionError
from gateway.service import GatewayService, RateLimitExceededError, UpstreamUnavailableError

router = APIRouter()

_UI_DIR = Path(__file__).resolve().parents[1] / "ui"
_PAGES_DIR = _UI_DIR / "pages"
_STATIC_DIR = _UI_DIR / "static"
_ROOT_DIR = Path(__file__).resolve().parents[3]
_ROUTER_METRICS_PATH = (
    Path(__file__).resolve().parents[1] / "routing" / "artifacts" / "router_metrics.json"
)
_BENCH_METRICS_PATH = _ROOT_DIR / "benchmarks" / "results" / "latest_benchmark.json"


def _read_json_if_exists(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _get_service(request: Request) -> GatewayService:
    svc: GatewayService = request.app.state.gateway_service
    return svc


def _resolve_tenant(request: Request, body: ChatCompletionRequest, x_tenant_id: str | None) -> str:
    if x_tenant_id:
        return x_tenant_id
    if body.user:
        return body.user
    if request.client and request.client.host:
        return request.client.host
    return "anonymous"


@router.get("/", response_class=HTMLResponse)
async def landing_page() -> HTMLResponse:
    html = await asyncio.to_thread((_PAGES_DIR / "landing.html").read_text, encoding="utf-8")
    return HTMLResponse(content=html)


@router.get("/playground", response_class=HTMLResponse)
async def playground_page() -> HTMLResponse:
    html = await asyncio.to_thread((_PAGES_DIR / "playground.html").read_text, encoding="utf-8")
    return HTMLResponse(content=html)


@router.get("/telemetry", response_class=HTMLResponse)
@router.get("/dashboard", response_class=HTMLResponse)
async def control_plane_dashboard() -> HTMLResponse:
    html = await asyncio.to_thread((_PAGES_DIR / "telemetry.html").read_text, encoding="utf-8")
    return HTMLResponse(content=html)


@router.get("/benchmarks", response_class=HTMLResponse)
async def benchmarks_page() -> HTMLResponse:
    html = await asyncio.to_thread((_PAGES_DIR / "benchmarks.html").read_text, encoding="utf-8")
    return HTMLResponse(content=html)


@router.get("/static/{asset_name}")
async def ui_static_asset(asset_name: str) -> FileResponse:
    if asset_name not in ("styles.css", "nav.js"):
        raise HTTPException(status_code=404, detail="Asset not found")
    path = _STATIC_DIR / asset_name
    media_type = "text/css" if asset_name.endswith(".css") else "application/javascript"
    return FileResponse(path, media_type=media_type)


@router.get("/v1/admin/ml-metrics")
async def admin_ml_metrics() -> dict[str, Any]:
    router_metrics = await asyncio.to_thread(_read_json_if_exists, _ROUTER_METRICS_PATH)
    latest_bench = await asyncio.to_thread(_read_json_if_exists, _BENCH_METRICS_PATH)
    return {"router_metrics": router_metrics, "latest_benchmark": latest_bench}


@router.get("/health/live")
async def health_live() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/health/ready")
async def health_ready(request: Request) -> dict[str, Any]:
    svc = _get_service(request)
    redis_ok = True
    redis_client = getattr(request.app.state, "redis_client", None)
    if redis_client is not None:
        try:
            await redis_client.ping()
        except Exception:
            redis_ok = False
    cb_states = {name: cb.state.name for name, cb in svc.circuit_breakers.items()}
    return {
        "status": "ready" if redis_ok else "degraded",
        "redis": redis_ok,
        "circuit_breakers": cb_states,
        "cache": await svc.cache.stats(),
        "ml_router_loaded": svc.router.scorer.is_ml_loaded,
    }


@router.get("/metrics")
async def prometheus_metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)


@router.get("/v1/models", response_model=ModelsListResponse)
async def list_models(request: Request) -> ModelsListResponse:
    svc = _get_service(request)
    cards = [
        ModelCard(
            id=spec.model_id,
            provider=spec.provider,
            tier=spec.tier,
            input_cost_per_1m_usd=spec.input_cost_per_1m_usd,
            output_cost_per_1m_usd=spec.output_cost_per_1m_usd,
        )
        for spec in svc.router.catalog.values()
    ]
    return ModelsListResponse(data=cards)


@router.get("/v1/admin/stats")
async def admin_stats(request: Request) -> dict[str, Any]:
    svc = _get_service(request)
    return {
        "cache": await svc.cache.stats(),
        "circuit_breakers": {
            name: {
                "state": cb.state.name,
                "remaining_open_sec": round(cb.remaining_open_seconds(), 2),
            }
            for name, cb in svc.circuit_breakers.items()
        },
        "models_registered": list(svc.router.catalog.keys()),
        "default_policy": svc.settings.default_routing_policy,
        "ml_router_loaded": svc.router.scorer.is_ml_loaded,
    }


@router.get("/v1/admin/traces")
async def admin_traces(
    request: Request,
    limit: int = Query(default=40, ge=1, le=200),
) -> dict[str, Any]:
    svc = _get_service(request)
    if svc.ledger is None:
        return {"traces": []}
    return {"traces": await svc.ledger.recent_traces(limit=limit)}


@router.get("/v1/admin/pareto")
async def admin_pareto(request: Request) -> dict[str, Any]:
    svc = _get_service(request)
    if svc.ledger is None:
        return {"total_requests": 0, "pareto_replay": []}
    return await svc.ledger.summary_and_pareto()


@router.post("/v1/admin/replay")
async def admin_replay(request: Request, body: PolicyReplayRequest) -> dict[str, Any]:
    svc = _get_service(request)
    if svc.ledger is None:
        return {"total_requests": 0}
    return await svc.ledger.replay_threshold(body.complexity_threshold)


@router.get("/v1/admin/quotas/{tenant_id}")
async def admin_quotas(request: Request, tenant_id: str) -> dict[str, float]:
    svc = _get_service(request)
    return await svc.quota_limiter.inspect(tenant_id)


@router.post("/v1/admin/mock-chaos")
async def admin_mock_chaos(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    """Proxy chaos configuration directly to configured Mock LLM upstream (for dashboard demos)."""
    svc = _get_service(request)
    url = f"{svc.settings.mock_llm_base_url.rstrip('/')}/admin/chaos"
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(url, json=payload)
        return dict(resp.json())


@router.post("/v1/admin/cache/clear")
async def clear_cache(request: Request) -> dict[str, str]:
    svc = _get_service(request)
    await svc.cache._vector_store.clear()
    redis_client = getattr(request.app.state, "redis_client", None)
    if redis_client is not None:
        keys = [k async for k in redis_client.scan_iter(match="gw:exact:*")]
        if keys:
            await redis_client.delete(*keys)
    return {"status": "cleared"}


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
    response: Response,
    x_tenant_id: str | None = Header(default=None),
    x_cache_control: str | None = Header(default=None),
    cache_control: str | None = Header(default=None),
) -> Any:
    svc = _get_service(request)
    tenant = _resolve_tenant(request, body, x_tenant_id)
    bypass_cache = any(
        val and "no-cache" in val.lower() for val in (x_cache_control, cache_control)
    )
    req_id = request.scope.get("state", {}).get("request_id")

    try:
        if body.stream:
            stream_iter, headers = await svc.stream_complete(
                request=body,
                tenant_id=tenant,
                bypass_cache=bypass_cache,
                request_id=req_id,
            )
            return StreamingResponse(
                stream_iter,
                media_type="text/event-stream",
                headers=headers,
            )

        completion_resp, headers = await svc.complete(
            request=body,
            tenant_id=tenant,
            bypass_cache=bypass_cache,
            request_id=req_id,
        )
        for k, v in headers.items():
            response.headers[k] = v
        return completion_resp

    except RateLimitExceededError as exc:
        return JSONResponse(
            status_code=429,
            content={"error": {"message": str(exc), "type": "rate_limit_exceeded"}},
            headers={
                "Retry-After": str(max(1, int(round(exc.decision.retry_after_sec)))),
                "X-RateLimit-Limit": str(exc.decision.limit_capacity),
                "X-RateLimit-Remaining": f"{exc.decision.remaining_tokens:.2f}",
            },
        )
    except QuotaExceededError as exc:
        status_code = 402 if exc.reservation.reason == "daily_budget_exceeded" else 429
        return JSONResponse(
            status_code=status_code,
            content={"error": {"message": str(exc), "type": exc.reservation.reason}},
            headers={"Retry-After": str(max(1, int(round(exc.reservation.retry_after_sec))))},
        )
    except PromptInjectionError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "message": str(exc),
                "score": exc.score,
                "rules": exc.rules,
                "type": "prompt_injection_blocked",
            },
        ) from exc
    except PIIDetectedError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message": str(exc), "entities": exc.findings, "type": "pii_policy_violation"},
        ) from exc
    except UpstreamUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail={"message": str(exc), "errors": exc.errors, "type": "upstream_unavailable"},
        ) from exc
