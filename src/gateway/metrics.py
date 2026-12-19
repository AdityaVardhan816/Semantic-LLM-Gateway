from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUESTS_TOTAL = Counter(
    "gateway_requests_total",
    "Total chat completion requests handled by the gateway.",
    ["provider", "model", "tier", "cache_status", "status_code"],
)

CACHE_OPERATIONS_TOTAL = Counter(
    "gateway_cache_operations_total",
    "Semantic & exact cache lookup outcomes.",
    ["tier", "outcome"],
)

ANTI_POISON_REJECTIONS_TOTAL = Counter(
    "gateway_anti_poison_rejections_total",
    "False semantic cache hits prevented by entity/negation/slot verifier.",
    ["reason"],
)

SINGLEFLIGHT_COALESCED_TOTAL = Counter(
    "gateway_singleflight_coalesced_total",
    "Concurrent cache-miss requests coalesced onto an in-flight leader call.",
)

REQUEST_DURATION_SECONDS = Histogram(
    "gateway_request_duration_seconds",
    "End-to-end request duration in seconds.",
    ["cache_status", "tier"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

STAGE_DURATION_SECONDS = Histogram(
    "gateway_stage_duration_seconds",
    "Per-stage execution latency inside the gateway pipeline.",
    ["stage"],
    buckets=(0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

TTFT_SECONDS = Histogram(
    "gateway_ttft_seconds",
    "Time to first token in seconds for upstream/cached responses.",
    ["provider", "tier"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0),
)

TOKENS_TOTAL = Counter(
    "gateway_tokens_total",
    "Total tokens processed across prompt and completion.",
    ["provider", "model", "token_type"],
)

COST_USD_TOTAL = Counter(
    "gateway_cost_usd_total",
    "Actual USD spend incurred by upstream calls.",
    ["provider", "model"],
)

COST_SAVED_USD_TOTAL = Counter(
    "gateway_cost_saved_usd_total",
    "Estimated USD saved via semantic caching, coalescing, and routing vs frontier baseline.",
    ["mechanism"],
)

RATE_LIMIT_REJECTIONS_TOTAL = Counter(
    "gateway_rate_limit_rejections_total",
    "Requests rejected by distributed token bucket rate limiter.",
    ["tenant_id"],
)

QUOTA_REJECTIONS_TOTAL = Counter(
    "gateway_quota_rejections_total",
    "Requests rejected by TPM or daily USD budget quota enforcement.",
    ["tenant_id", "quota_type"],
)

CIRCUIT_BREAKER_STATE = Gauge(
    "gateway_circuit_breaker_state",
    "Circuit breaker state per provider (0=closed, 1=half_open, 2=open).",
    ["provider"],
)

PROVIDER_FAILOVERS_TOTAL = Counter(
    "gateway_provider_failovers_total",
    "Number of requests that failed over to a backup provider.",
    ["from_provider", "to_provider"],
)

PII_DETECTIONS_TOTAL = Counter(
    "gateway_pii_detections_total",
    "Secrets or PII occurrences detected by guardrail middleware.",
    ["entity_type", "action"],
)

PROMPT_INJECTIONS_TOTAL = Counter(
    "gateway_prompt_injections_total",
    "Prompt injection or jailbreak attempts detected.",
    ["action"],
)

SHADOW_EVALS_TOTAL = Counter(
    "gateway_shadow_evals_total",
    "Background shadow comparisons executed against frontier tier.",
)

SHADOW_AGREEMENT_SCORE = Histogram(
    "gateway_shadow_agreement_score",
    "Semantic agreement score between fast tier and frontier shadow response.",
    buckets=(0.2, 0.4, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0),
)
