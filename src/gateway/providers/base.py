from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from gateway.schemas import ChatMessage


class ProviderError(RuntimeError):
    """Unified upstream provider failure carrying retryability metadata."""

    def __init__(
        self,
        provider: str,
        message: str,
        status_code: int = 502,
        retryable: bool = True,
    ) -> None:
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        super().__init__(f"[{provider}] HTTP {status_code}: {message}")


@dataclass(frozen=True)
class ProviderCompletion:
    content: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float


@dataclass(frozen=True)
class StreamTokenEvent:
    delta_text: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def estimate_token_count(text: str) -> int:
    """Fast heuristic token estimator (~4 chars/token) when upstream omits usage."""
    return max(1, (len(text) + 3) // 4)


class BaseLLMProvider(ABC):
    """Abstract async provider adapter."""

    name: str

    @abstractmethod
    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> ProviderCompletion: ...

    @abstractmethod
    def stream(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> AsyncIterator[StreamTokenEvent]: ...
