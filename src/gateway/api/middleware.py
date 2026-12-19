from __future__ import annotations

import time
import uuid

import structlog
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = structlog.get_logger(__name__)


class RequestContextMiddleware:
    """Zero-overhead pure ASGI middleware attaching X-Request-ID and structured access logs."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        req_headers = dict(scope.get("headers", []))
        raw_req_id = req_headers.get(b"x-request-id")
        req_id = (
            raw_req_id.decode("latin-1") if raw_req_id else f"req-{uuid.uuid4().hex[:16]}"
        )
        scope.setdefault("state", {})["request_id"] = req_id

        method = scope.get("method", "")
        path = scope.get("path", "")
        t0 = time.perf_counter()

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id, method=method, path=path)

        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = MutableHeaders(scope=message)
                if "x-request-id" not in headers:
                    headers.append("x-request-id", req_id)
            await send(message)

        await self.app(scope, receive, send_wrapper)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not path.startswith("/metrics"):
            logger.info("http_request", status_code=status_code, latency_ms=elapsed_ms)
