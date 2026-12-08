"""High-capability reasoning LLM component."""

from __future__ import annotations

from backend.components.llm_base import BaseLLMComponent
from backend.providers.base import ModelProvider


class AdvancedLLMComponent(BaseLLMComponent):
    """Capable reasoning LLM for complex queries and confidence escalations."""

    def __init__(
        self,
        provider: ModelProvider,
        model_name: str,
        timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(
            component_name="advanced_llm",
            model_name=model_name,
            description="Capable reasoning LLM for multi-step analysis, comparisons, and escalated requests.",
            provider=provider,
            system_instruction=(
                "You are NeuroRoute's advanced reasoning engine. Break down complex questions carefully, "
                "evaluate trade-offs and limitations rigorously, ground claims in any supplied sources or "
                "tool outputs, and state uncertainty explicitly when evidence is incomplete."
            ),
            timeout_seconds=timeout_seconds,
        )
