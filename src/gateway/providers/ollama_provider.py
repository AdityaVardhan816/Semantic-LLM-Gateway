from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.providers.base import (
    BaseLLMProvider,
    ProviderCompletion,
    ProviderError,
    StreamTokenEvent,
    estimate_token_count,
)
from gateway.schemas import ChatMessage


class OllamaProvider(BaseLLMProvider):
    """Local Ollama /api/chat adapter supporting sync and NDJSON streaming."""

    def __init__(
        self,
        base_url: str,
        client: httpx.AsyncClient,
        timeout_sec: float = 60.0,
    ) -> None:
        self.name = "ollama"
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._timeout = timeout_sec

    @staticmethod
    def _payload(
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        return {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
            "options": options,
        }

    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> ProviderCompletion:
        t0 = time.perf_counter()
        url = f"{self._base_url}/api/chat"
        payload = self._payload(model, messages, temperature, max_tokens, stream=False)
        try:
            resp = await self._client.post(url, json=payload, timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, str(exc), 503, retryable=True) from exc

        if resp.status_code >= 400:
            raise ProviderError(self.name, resp.text[:300], resp.status_code, retryable=True)

        data = resp.json()
        content = data["message"]["content"]
        return ProviderCompletion(
            content=content,
            model=data.get("model", model),
            provider=self.name,
            prompt_tokens=int(
                data.get("prompt_eval_count")
                or estimate_token_count(" ".join(m.content for m in messages))
            ),
            completion_tokens=int(data.get("eval_count") or estimate_token_count(content)),
            ttft_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    async def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> AsyncIterator[StreamTokenEvent]:
        url = f"{self._base_url}/api/chat"
        payload = self._payload(model, messages, temperature, max_tokens, stream=True)
        try:
            async with self._client.stream(
                "POST", url, json=payload, timeout=self._timeout
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise ProviderError(
                        self.name,
                        body.decode("utf-8", errors="ignore")[:300],
                        resp.status_code,
                        retryable=True,
                    )
                prompt_tok = estimate_token_count(" ".join(m.content for m in messages))
                collected: list[str] = []
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    delta = data.get("message", {}).get("content", "")
                    done = bool(data.get("done", False))
                    if delta:
                        collected.append(delta)
                    yield StreamTokenEvent(
                        delta_text=delta or None,
                        finish_reason="stop" if done else None,
                        prompt_tokens=prompt_tok if done else None,
                        completion_tokens=estimate_token_count("".join(collected))
                        if done
                        else None,
                    )
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, str(exc), 503, retryable=True) from exc
