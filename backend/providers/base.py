"""Abstract base classes and shared result types for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class ProviderError(RuntimeError):
    """Base error for model provider failures."""

    def __init__(self, message: str, error_code: str = "provider_error", retryable: bool = False) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retryable = retryable
        self.dispatched = True
        self.provider_endpoint: str | None = None
        self.diagnostics: dict[str, Any] = {}
        self.response: ProviderResponse | None = None
        self.availability: dict[str, Any] | None = None


class MissingCredentialsError(ProviderError):
    """Raised when required provider credentials are absent."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="missing_credentials", retryable=False)
        self.dispatched = False


class ProviderAuthenticationError(ProviderError):
    """Raised when provider credentials are invalid or unauthorized."""

    def __init__(self, message: str, error_code: str = "invalid_credentials") -> None:
        super().__init__(message, error_code=error_code, retryable=False)


class ProviderTimeoutError(ProviderError):
    """Raised when a provider call exceeds the configured timeout."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="timeout", retryable=True)


class ProviderRateLimitError(ProviderError):
    """Raised when a provider rejects a request due to rate limiting."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="rate_limit", retryable=True)


@dataclass
class ProviderResponse:
    """Normalized response returned by any ModelProvider implementation."""

    text: str
    provider: str
    model_name: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost: float | None = None
    cost_status: str = "unavailable"
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class ModelProvider(ABC):
    """Abstract interface for callable LLM providers."""

    provider_name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if credentials and configuration are present."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        model_name: str,
        system_instruction: str | None = None,
        timeout_seconds: float | None = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        """Execute inference and return text, token usage, latency, and cost metadata."""

    @abstractmethod
    def estimate_cost(
        self,
        model_name: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> tuple[float | None, str]:
        """Compute estimated USD cost and cost_status ('calculated', 'estimated', or 'unavailable')."""
