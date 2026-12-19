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


class OpenAICompatibleProvider(BaseLLMProvider):
    """Adapter for OpenAI and OpenAI-compatible HTTP inference servers (including vLLM & Mock LLM)."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        client: httpx.AsyncClient,
        timeout_sec: float = 30.0,
    ) -> None:
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = client
        self._timeout = timeout_sec

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _build_payload(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "stream": stream,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return payload

    @staticmethod
    def _is_retryable_status(status_code: int) -> bool:
        return status_code == 429 or status_code >= 500

    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> ProviderCompletion:
        t0 = time.perf_counter()
        url = f"{self._base_url}/v1/chat/completions"
        payload = self._build_payload(model, messages, temperature, max_tokens, stream=False)

        try:
            resp = await self._client.post(
                url, json=payload, headers=self._headers(), timeout=self._timeout
            )
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, str(exc), status_code=503, retryable=True) from exc

        if resp.status_code >= 400:
            raise ProviderError(
                self.name,
                resp.text[:300],
                status_code=resp.status_code,
                retryable=self._is_retryable_status(resp.status_code),
            )

        data = resp.json()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens") or estimate_token_count(
            " ".join(m.content for m in messages)
        )
        completion_tokens = usage.get("completion_tokens") or estimate_token_count(content)
        return ProviderCompletion(
            content=content,
            model=data.get("model", model),
            provider=self.name,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            ttft_ms=round(ttft_ms, 2),
        )

    async def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> AsyncIterator[StreamTokenEvent]:
        url = f"{self._base_url}/v1/chat/completions"
        payload = self._build_payload(model, messages, temperature, max_tokens, stream=True)

        try:
            async with self._client.stream(
                "POST", url, json=payload, headers=self._headers(), timeout=self._timeout
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise ProviderError(
                        self.name,
                        body.decode("utf-8", errors="ignore")[:300],
                        status_code=resp.status_code,
                        retryable=self._is_retryable_status(resp.status_code),
                    )

                prompt_tok = estimate_token_count(" ".join(m.content for m in messages))
                collected: list[str] = []
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    chunk = json.loads(raw)
                    choice = chunk["choices"][0]
                    delta = choice.get("delta", {}).get("content")
                    finish = choice.get("finish_reason")
                    if delta:
                        collected.append(delta)
                    if delta or finish:
                        yield StreamTokenEvent(
                            delta_text=delta,
                            finish_reason=finish,
                            prompt_tokens=prompt_tok if finish else None,
                            completion_tokens=(
                                estimate_token_count("".join(collected)) if finish else None
                            ),
                        )
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, str(exc), status_code=503, retryable=True) from exc
