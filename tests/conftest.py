from __future__ import annotations

import socket
import threading
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import fakeredis.aioredis
import httpx
import pytest
import uvicorn

from gateway.config import Settings
from gateway.main import create_app
from mock_llm.server import ChaosConfig, create_mock_llm_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="session")
def mock_llm_url() -> Iterator[str]:
    """Run a real HTTP Mock LLM server on a free localhost port for the test session."""
    port = _find_free_port()
    mock_app = create_mock_llm_app(
        ChaosConfig(base_ttft_ms_fast=15.0, base_ttft_ms_frontier=25.0, token_delay_ms=1.0)
    )
    config = uvicorn.Config(mock_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 10.0
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=0.5)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.05)

    yield base_url
    server.should_exit = True
    thread.join(timeout=3.0)


@pytest.fixture(autouse=True)
def reset_mock_chaos(mock_llm_url: str) -> Iterator[None]:
    """Ensure clean chaos config before each test."""
    httpx.post(
        f"{mock_llm_url}/admin/chaos",
        json=ChaosConfig(
            base_ttft_ms_fast=15.0,
            base_ttft_ms_frontier=25.0,
            token_delay_ms=1.0,
            failing_models={},
        ).model_dump(),
        timeout=2.0,
    )
    yield


@pytest.fixture
async def gateway_client(mock_llm_url: str, tmp_path: Path) -> AsyncIterator[httpx.AsyncClient]:
    """Provide an AsyncClient wired to a fresh Gateway FastAPI app with isolated telemetry DB."""
    telemetry_db = tmp_path / "telemetry.db"
    settings = Settings(
        gateway_env="local",
        mock_llm_base_url=mock_llm_url,
        telemetry_db_url=f"sqlite+aiosqlite:///{telemetry_db.as_posix()}",
        vector_store_backend="usearch",
        embedding_backend="hash_ngram",
        semantic_similarity_threshold=0.72,
        rate_limit_capacity=100,
        rate_limit_refill_per_sec=50.0,
        tpm_limit_per_min=500_000,
        daily_usd_budget=100.0,
        cb_failure_threshold=2,
        cb_recovery_timeout_sec=1.0,
        max_retries=1,
        pii_guard_mode="redact",
        injection_guard_mode="block",
        log_level="WARNING",
    )
    fake_redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    app = create_app(settings_override=settings, redis_override=fake_redis)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testgateway") as ac:
            yield ac
