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


class GeminiProvider(BaseLLMProvider):
    """Google Gemini REST API adapter (generateContent + SSE streamGenerateContent)."""

    def __init__(
        self,
        api_key: str,
        client: httpx.AsyncClient,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_sec: float = 30.0,
    ) -> None:
        self.name = "gemini"
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._timeout = timeout_sec

    @staticmethod
    def _to_gemini_payload(
        messages: list[ChatMessage], temperature: float, max_tokens: int | None
    ) -> dict[str, Any]:
        system_texts = [m.content for m in messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if max_tokens is not None:
            payload["generationConfig"]["maxOutputTokens"] = max_tokens
        if system_texts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_texts)}]}
        return payload

    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> ProviderCompletion:
        if not self._api_key:
            raise ProviderError(self.name, "GEMINI_API_KEY not configured", 401, retryable=False)

        t0 = time.perf_counter()
        url = f"{self._base_url}/models/{model}:generateContent?key={self._api_key}"
        payload = self._to_gemini_payload(messages, temperature, max_tokens)

        try:
            resp = await self._client.post(url, json=payload, timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, str(exc), 503, retryable=True) from exc

        if resp.status_code >= 400:
            raise ProviderError(
                self.name,
                resp.text[:300],
                status_code=resp.status_code,
                retryable=resp.status_code == 429 or resp.status_code >= 500,
            )

        data = resp.json()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts)
        meta = data.get("usageMetadata", {})
        return ProviderCompletion(
            content=text,
            model=model,
            provider=self.name,
            prompt_tokens=int(
                meta.get("promptTokenCount")
                or estimate_token_count(" ".join(m.content for m in messages))
            ),
            completion_tokens=int(
                meta.get("candidatesTokenCount") or estimate_token_count(text)
            ),
            ttft_ms=round(ttft_ms, 2),
        )

    async def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> AsyncIterator[StreamTokenEvent]:
        if not self._api_key:
            raise ProviderError(self.name, "GEMINI_API_KEY not configured", 401, retryable=False)

        url = f"{self._base_url}/models/{model}:streamGenerateContent?alt=sse&key={self._api_key}"
        payload = self._to_gemini_payload(messages, temperature, max_tokens)

        try:
            async with self._client.stream(
                "POST", url, json=payload, timeout=self._timeout
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise ProviderError(
                        self.name,
                        body.decode("utf-8", errors="ignore")[:300],
                        status_code=resp.status_code,
                        retryable=resp.status_code == 429 or resp.status_code >= 500,
                    )
                prompt_tok = estimate_token_count(" ".join(m.content for m in messages))
                collected: list[str] = []
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = json.loads(line[5:].strip())
                    candidates = data.get("candidates", [])
                    if not candidates:
                        continue
                    parts = candidates[0].get("content", {}).get("parts", [])
                    delta = "".join(p.get("text", "") for p in parts)
                    finish = candidates[0].get("finishReason")
                    if delta:
                        collected.append(delta)
                    yield StreamTokenEvent(
                        delta_text=delta or None,
                        finish_reason="stop" if finish else None,
                        prompt_tokens=prompt_tok if finish else None,
                        completion_tokens=estimate_token_count("".join(collected))
                        if finish
                        else None,
                    )
        except httpx.HTTPError as exc:
            raise ProviderError(self.name, str(exc), 503, retryable=True) from exc
