from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gateway_env: Literal["local", "production"] = "local"
    gateway_host: str = "0.0.0.0"
    gateway_port: int = 8000
    log_level: str = "INFO"

    # Infrastructure backends
    redis_url: str = "redis://localhost:6379/0"
    postgres_dsn: str = "postgresql+asyncpg://gateway:gateway@localhost:5432/llm_gateway"
    telemetry_db_url: str = "sqlite+aiosqlite:///./gateway_telemetry.db"
    use_external_redis: bool = False
    use_pgvector: bool = False

    # Semantic Cache, HNSW & Anti-Poisoning
    vector_store_backend: Literal["usearch", "numpy", "pgvector"] = "usearch"
    embedding_backend: Literal["fastembed", "hash_ngram"] = "hash_ngram"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    semantic_similarity_threshold: float = Field(default=0.88, ge=0.5, le=1.0)
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    cache_max_entries: int = Field(default=20_000, ge=10)
    cache_max_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    enable_anti_poison_guard: bool = True
    enable_singleflight: bool = True

    # Routing Policy & Trained ML Router
    default_routing_policy: Literal[
        "cost_aware", "quality_first", "latency_first", "pinned", "adaptive"
    ] = "cost_aware"
    router_mode: Literal["hybrid_ml", "heuristic"] = "hybrid_ml"
    router_artifact_path: str = "src/gateway/routing/artifacts/router_model.joblib"
    complexity_threshold: float = Field(default=0.48, ge=0.0, le=1.0)
    shadow_eval_sample_rate: float = Field(default=0.0, ge=0.0, le=1.0)

    # Resilience, RPM, TPM & Daily Budget Quotas
    rate_limit_capacity: int = Field(default=60, ge=1)
    rate_limit_refill_per_sec: float = Field(default=10.0, gt=0.0)
    tpm_limit_per_min: int = Field(default=120_000, ge=100)
    daily_usd_budget: float = Field(default=50.0, gt=0.0)
    cb_failure_threshold: int = Field(default=5, ge=1)
    cb_recovery_timeout_sec: float = Field(default=15.0, gt=0.0)
    request_timeout_sec: float = Field(default=30.0, gt=0.1)
    max_retries: int = Field(default=2, ge=0, le=5)

    # Security Guardrails
    pii_guard_mode: Literal["off", "redact", "block"] = "redact"
    entropy_secret_threshold: float = Field(default=4.2, ge=3.0, le=6.0)
    injection_guard_mode: Literal["off", "flag", "block"] = "block"
    injection_block_threshold: float = Field(default=0.65, ge=0.1, le=1.0)

    # OpenTelemetry
    otel_service_name: str = "semantic-llm-gateway"
    otel_exporter_otlp_endpoint: str = ""

    # Provider Endpoints & Keys
    mock_llm_base_url: str = "http://127.0.0.1:8001"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_api_key: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    enable_real_providers: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
