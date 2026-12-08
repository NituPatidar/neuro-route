"""Base interface and structured result types for NeuroRoute computational components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ComponentCapabilities:
    name: str
    component_type: str  # "llm", "tool", "retrieval", "verifier"
    description: str
    supports_tokens: bool = False
    model_name: str | None = None
    provider: str | None = None


@dataclass
class ComponentResult:
    component_name: str
    status: str  # "completed" or "failed"
    output_text: str
    latency_ms: float
    provider: str | None = None
    model_name: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost: float | None = None
    cost_status: str = "not_applicable"
    error_message: str | None = None
    error_code: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ComputationalComponent(ABC):
    """Uniform contract for all NeuroRoute callable components."""

    @abstractmethod
    def capabilities(self) -> ComponentCapabilities:
        """Describe component type, capabilities, and metadata."""

    @abstractmethod
    def is_available(self) -> tuple[bool, str | None]:
        """Return (is_available, reason_if_unavailable)."""

    @abstractmethod
    def execute(self, context: dict[str, Any]) -> ComponentResult:
        """Execute the component using structured shared execution context."""
