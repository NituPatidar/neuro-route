"""Lightweight fast LLM component."""

from __future__ import annotations

from backend.components.llm_base import BaseLLMComponent
from backend.providers.base import ModelProvider


class FastLLMComponent(BaseLLMComponent):
    """Low-latency, cost-efficient language model component."""

    def __init__(
        self,
        provider: ModelProvider,
        model_name: str,
        timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(
            component_name="fast_llm",
            model_name=model_name,
            description="Lightweight fast LLM for simple queries, tool formatting, and initial RAG synthesis.",
            provider=provider,
            system_instruction=(
                "You are NeuroRoute's fast inference assistant. Answer clearly, accurately, and concisely. "
                "When retrieved document context or calculation outputs are provided, rely strictly on them "
                "and do not fabricate facts or numbers."
            ),
            timeout_seconds=timeout_seconds,
        )
