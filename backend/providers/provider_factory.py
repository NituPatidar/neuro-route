"""Provider factory for constructing configured LLM provider adapters."""

from __future__ import annotations

from backend.config import Config
from backend.providers.base import ModelProvider, ProviderError
from backend.providers.gemini_provider import GeminiProvider
from backend.services.cost_tracker import CostTracker


def create_provider(config: Config, cost_tracker: CostTracker) -> ModelProvider:
    """Instantiate the configured ModelProvider."""
    provider_name = (config.llm_provider or "gemini").strip().lower()
    if provider_name == "gemini":
        return GeminiProvider(
            api_key=config.gemini_api_key,
            cost_tracker=cost_tracker,
            default_timeout_seconds=float(config.max_execution_time_seconds),
        )
    raise ProviderError(f"Unsupported LLM provider '{provider_name}'.", error_code="unsupported_provider")
