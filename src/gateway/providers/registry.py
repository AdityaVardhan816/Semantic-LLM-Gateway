from __future__ import annotations

import httpx

from gateway.config import Settings
from gateway.providers.base import BaseLLMProvider
from gateway.providers.gemini_provider import GeminiProvider
from gateway.providers.ollama_provider import OllamaProvider
from gateway.providers.openai_provider import OpenAICompatibleProvider
from gateway.routing.router import ModelSpec


def build_model_catalog(settings: Settings) -> dict[str, ModelSpec]:
    """Build active model catalog with pricing & ordered failover chains."""
    catalog: dict[str, ModelSpec] = {
        "mock-fast-8b": ModelSpec(
            model_id="mock-fast-8b",
            provider="mock_primary",
            tier="fast",
            input_cost_per_1m_usd=0.15,
            output_cost_per_1m_usd=0.60,
            fallback_model_id="mock-backup-8b",
            fallback_provider="mock_backup",
        ),
        "mock-backup-8b": ModelSpec(
            model_id="mock-backup-8b",
            provider="mock_backup",
            tier="fast",
            input_cost_per_1m_usd=0.20,
            output_cost_per_1m_usd=0.70,
            fallback_model_id=None,
            fallback_provider=None,
        ),
        "mock-frontier-70b": ModelSpec(
            model_id="mock-frontier-70b",
            provider="mock_primary",
            tier="frontier",
            input_cost_per_1m_usd=2.50,
            output_cost_per_1m_usd=10.00,
            fallback_model_id="mock-backup-frontier",
            fallback_provider="mock_backup",
        ),
        "mock-backup-frontier": ModelSpec(
            model_id="mock-backup-frontier",
            provider="mock_backup",
            tier="frontier",
            input_cost_per_1m_usd=3.00,
            output_cost_per_1m_usd=12.00,
            fallback_model_id=None,
            fallback_provider=None,
        ),
    }

    if settings.openai_api_key:
        catalog["gpt-4o-mini"] = ModelSpec(
            model_id="gpt-4o-mini",
            provider="openai",
            tier="fast",
            input_cost_per_1m_usd=0.15,
            output_cost_per_1m_usd=0.60,
            fallback_model_id="mock-fast-8b",
            fallback_provider="mock_primary",
        )
        catalog["gpt-4o"] = ModelSpec(
            model_id="gpt-4o",
            provider="openai",
            tier="frontier",
            input_cost_per_1m_usd=2.50,
            output_cost_per_1m_usd=10.00,
            fallback_model_id="mock-frontier-70b",
            fallback_provider="mock_primary",
        )

    if settings.gemini_api_key:
        catalog["gemini-2.5-flash"] = ModelSpec(
            model_id="gemini-2.5-flash",
            provider="gemini",
            tier="fast",
            input_cost_per_1m_usd=0.15,
            output_cost_per_1m_usd=0.60,
            fallback_model_id="mock-fast-8b",
            fallback_provider="mock_primary",
        )
        catalog["gemini-2.5-pro"] = ModelSpec(
            model_id="gemini-2.5-pro",
            provider="gemini",
            tier="frontier",
            input_cost_per_1m_usd=1.25,
            output_cost_per_1m_usd=5.00,
            fallback_model_id="mock-frontier-70b",
            fallback_provider="mock_primary",
        )

    if settings.enable_real_providers:
        catalog["llama3.1:8b"] = ModelSpec(
            model_id="llama3.1:8b",
            provider="ollama",
            tier="fast",
            input_cost_per_1m_usd=0.0,
            output_cost_per_1m_usd=0.0,
            fallback_model_id="mock-fast-8b",
            fallback_provider="mock_primary",
        )

    return catalog


def build_providers(
    settings: Settings, client: httpx.AsyncClient
) -> dict[str, BaseLLMProvider]:
    """Instantiate configured upstream provider clients."""
    providers: dict[str, BaseLLMProvider] = {
        "mock_primary": OpenAICompatibleProvider(
            name="mock_primary",
            base_url=settings.mock_llm_base_url,
            api_key="mock-primary-key",
            client=client,
            timeout_sec=settings.request_timeout_sec,
        ),
        "mock_backup": OpenAICompatibleProvider(
            name="mock_backup",
            base_url=settings.mock_llm_base_url,
            api_key="mock-backup-key",
            client=client,
            timeout_sec=settings.request_timeout_sec,
        ),
    }
    if settings.openai_api_key:
        providers["openai"] = OpenAICompatibleProvider(
            name="openai",
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            client=client,
            timeout_sec=settings.request_timeout_sec,
        )
    if settings.gemini_api_key:
        providers["gemini"] = GeminiProvider(
            api_key=settings.gemini_api_key,
            client=client,
            timeout_sec=settings.request_timeout_sec,
        )
    if settings.enable_real_providers:
        providers["ollama"] = OllamaProvider(
            base_url=settings.ollama_base_url,
            client=client,
            timeout_sec=settings.request_timeout_sec,
        )
    return providers
