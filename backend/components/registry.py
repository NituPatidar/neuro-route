"""Component registry managing callable components and availability status."""

from __future__ import annotations

from typing import Any

from backend.components.advanced_llm import AdvancedLLMComponent
from backend.components.base import ComputationalComponent
from backend.components.calculator import CalculatorComponent
from backend.components.fast_llm import FastLLMComponent
from backend.components.rag_pipeline import RAGPipelineComponent
from backend.components.verifier import VerifierComponent
from backend.config import Config
from backend.providers.base import ModelProvider


class ComponentRegistry:
    """Holds all computational components and reports their live availability."""

    def __init__(self, components: dict[str, ComputationalComponent]) -> None:
        self._components = components

    @classmethod
    def from_config(cls, config: Config, provider: ModelProvider) -> "ComponentRegistry":
        components: dict[str, ComputationalComponent] = {
            "fast_llm": FastLLMComponent(
                provider=provider,
                model_name=config.gemini_fast_model,
                timeout_seconds=float(config.max_execution_time_seconds),
            ),
            "advanced_llm": AdvancedLLMComponent(
                provider=provider,
                model_name=config.gemini_advanced_model,
                timeout_seconds=float(config.max_execution_time_seconds),
            ),
            "calculator": CalculatorComponent(),
            "rag_pipeline": RAGPipelineComponent(
                embedding_model=config.embedding_model,
                top_k=config.rag_top_k,
                chunk_size=config.rag_chunk_size,
                chunk_overlap=config.rag_chunk_overlap,
            ),
            "verifier": VerifierComponent(
                provider=provider,
                verifier_model=config.gemini_fast_model,
                timeout_seconds=float(config.verifier_timeout_seconds),
                min_provider_timeout_seconds=float(config.min_provider_timeout_seconds),
            ),
        }
        return cls(components)

    def get(self, name: str) -> ComputationalComponent | None:
        return self._components.get(name)

    def list_names(self) -> list[str]:
        return list(self._components.keys())

    def status_summary(self) -> dict[str, dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for name, comp in self._components.items():
            caps = comp.capabilities()
            avail, reason = comp.is_available()
            summary[name] = {
                "type": caps.component_type,
                "description": caps.description,
                "available": avail,
                "unavailable_reason": reason,
                "provider": caps.provider,
                "model_name": caps.model_name,
                "supports_tokens": caps.supports_tokens,
            }
        return summary
