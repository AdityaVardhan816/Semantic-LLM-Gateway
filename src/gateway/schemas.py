from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="auto", description="Target model ID or 'auto' for smart routing.")
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=512, ge=1, le=16384)
    stream: bool = False
    user: str | None = Field(default=None, description="Optional tenant/user identifier for quotas.")
    routing_policy: (
        Literal["cost_aware", "quality_first", "latency_first", "pinned", "adaptive"] | None
    ) = None
    metadata: dict[str, Any] | None = None


class UsageStats(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatChoice(BaseModel):
    index: int = 0
    message: ChoiceMessage
    finish_reason: str = "stop"


class GatewayTelemetry(BaseModel):
    request_id: str
    trace_id: str
    cache_status: Literal["EXACT_HIT", "SEMANTIC_HIT", "COALESCED", "MISS", "BYPASS"]
    similarity: float | None = None
    anti_poison_rejected_reason: str | None = None
    singleflight_coalesced: bool = False
    provider: str
    model_tier: Literal["fast", "frontier", "cache"]
    router_backend: str = "heuristic"
    complexity_score: float
    actual_cost_usd: float
    baseline_cost_usd: float
    cost_saved_usd: float
    latency_ms: float
    pii_redacted: int = 0
    injection_score: float = 0.0
    spans_ms: dict[str, float] = Field(default_factory=dict)


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:20]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatChoice]
    usage: UsageStats
    gateway: GatewayTelemetry | None = None


class StreamDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: StreamDelta
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    provider: str
    tier: Literal["fast", "frontier"]
    input_cost_per_1m_usd: float
    output_cost_per_1m_usd: float


class ModelsListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class PolicyReplayRequest(BaseModel):
    complexity_threshold: float = Field(default=0.48, ge=0.0, le=1.0)
    semantic_similarity_threshold: float = Field(default=0.88, ge=0.5, le=1.0)
