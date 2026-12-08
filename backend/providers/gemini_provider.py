"""Google Gemini provider adapter for Interactions and Generate Content."""

from __future__ import annotations

import math
import re
import time
from typing import Any

from backend.providers.base import (
    MissingCredentialsError,
    ModelProvider,
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponse,
    ProviderTimeoutError,
)
from backend.services.cost_tracker import CostTracker

def _exception_diagnostics(exc: Exception) -> dict[str, Any]:
    cause_types = []
    cause = exc.__cause__
    while cause is not None and len(cause_types) < 4:
        cause_types.append(type(cause).__name__)
        cause = cause.__cause__

    details: dict[str, Any] = {"exception_type": type(exc).__name__, "cause_types": cause_types}
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and 100 <= status_code <= 599:
        details["http_status"] = status_code
    api_status = getattr(exc, "status", None)
    body = getattr(exc, "body", None)
    if api_status is None and isinstance(body, dict):
        error_body = body.get("error", body)
        if isinstance(error_body, dict):
            api_status = error_body.get("status")
    if isinstance(api_status, str) and re.fullmatch(r"[A-Z_]{1,40}", api_status):
        details["api_status"] = api_status
    return details


def _classify_gemini_exception(exc: Exception, details: dict[str, Any]) -> ProviderError:
    status = details.get("http_status")
    api_status = details.get("api_status")
    exception_types = {details["exception_type"], *details["cause_types"]}
    # Some adapters only expose unstructured errors. A structured HTTP status takes priority.
    text = str(exc).lower() if status is None else ""
    if status in {408, 504} or (status is None and api_status == "DEADLINE_EXCEEDED"):
        return ProviderTimeoutError("Gemini reported a request deadline error.")
    if status is not None and status >= 500:
        return ProviderError("Gemini reported a server error.", "server_error", True)
    if status == 429 or api_status == "RESOURCE_EXHAUSTED" or "RateLimitError" in exception_types or re.search(
        r"\b(?:429|quota|rate limit|resource_exhausted)\b", text
    ):
        return ProviderRateLimitError("Gemini reported a rate limit or quota error.")
    credentials_text = str(exc).lower() if status == 400 else text
    if status == 401 or api_status == "UNAUTHENTICATED" or re.search(
        r"\b(?:401|api_key_invalid|api key not valid|invalid api key|unauthenticated)\b", credentials_text
    ):
        return ProviderAuthenticationError("Gemini authentication failed.")
    if status == 403 or api_status == "PERMISSION_DENIED" or re.search(r"\b(?:403|permission_denied)\b", text):
        return ProviderAuthenticationError("Gemini permission denied.", "permission_denied")
    if status == 400 or api_status == "INVALID_ARGUMENT":
        return ProviderError("Gemini rejected the request.", "bad_request")
    if status == 404 or api_status == "NOT_FOUND":
        return ProviderError("Gemini resource or model not found.", "not_found")
    if (status is not None and 400 <= status < 500) or "APIResponseValidationError" in exception_types:
        return ProviderError("Gemini reported a client error.", "client_error")

    if "PoolTimeout" in exception_types:
        error = ProviderError("Local Gemini connection pool timed out before dispatch.", "local_pool_timeout")
        error.dispatched = False
        return error
    if isinstance(exc, (TypeError, ValueError)) or exception_types & {"InvalidURL", "UnsupportedProtocol", "LocalProtocolError"}:
        error = ProviderError("Local Gemini SDK could not prepare or dispatch the request.", "local_sdk_error")
        error.dispatched = False
        return error
    if exception_types & {"APITimeoutError", "TimeoutError", "TimeoutException", "ReadTimeout", "ConnectTimeout", "WriteTimeout"}:
        return ProviderTimeoutError("Gemini transport reported a timeout.")
    if api_status in {"INTERNAL", "UNAVAILABLE"} or exception_types & {"InternalServerError", "ServerError"} or re.search(
        r"\b(?:500|502|503|unavailable)\b", text
    ):
        return ProviderError("Gemini reported a server error.", "server_error", True)
    if exception_types & {"APIConnectionError", "ConnectError"} or "connection" in text:
        return ProviderError("Gemini connection failed.", "connection_error", True)
    if re.search(r"\b(?:timed out|timeout|deadline_exceeded)\b", text):
        return ProviderTimeoutError("Gemini reported a timeout.")
    if re.search(r"\b(?:bad request|invalid argument|not found)\b", text):
        return ProviderError("Gemini reported a client error.", "client_error")
    return ProviderError("Gemini SDK reported an error.", "api_error", True)


class GeminiProvider(ModelProvider):
    """Calls Gemini via Interactions, with GenerateContent available for a retry."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        cost_tracker: CostTracker,
        default_timeout_seconds: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.cost_tracker = cost_tracker
        self.default_timeout_seconds = default_timeout_seconds
        self._client = client

    def is_configured(self) -> bool:
        return bool(self.api_key) or self._client is not None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise MissingCredentialsError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env to run LLM inference."
            )
        from google import genai
        from google.genai import types

        self._client = genai.Client(
        api_key=self.api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=1
            )
        )
    )
        return self._client

    def estimate_cost(
        self,
        model_name: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> tuple[float | None, str]:
        return self.cost_tracker.calculate_cost(model_name, input_tokens, output_tokens)

    def generate(
        self,
        prompt: str,
        *,
        model_name: str,
        system_instruction: str | None = None,
        timeout_seconds: float | None = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        timeout = self.default_timeout_seconds if timeout_seconds is None else float(timeout_seconds)
        if not math.isfinite(timeout) or timeout <= 0.0:
            error = ProviderError("Execution time budget exhausted before provider call.", "budget_timeout")
            error.dispatched = False
            raise error

        request_kwargs: dict[str, Any] = {
            "model": model_name,
            "input": prompt,
            "store": False,
            "timeout": timeout,
            # Keep SDK follow-up requests inside NeuroRoute's own call budget.
            "automatic_continuation": False,
        }
        if system_instruction:
            request_kwargs["system_instruction"] = system_instruction

        start = time.perf_counter()
        endpoint = None
        try:
            client = self._get_client()
            models = getattr(client, "models", None)
            use_alternate = kwargs.get("alternate_endpoint") is True and callable(
                getattr(models, "generate_content", None)
            )
            endpoint = "generate_content" if use_alternate else "interactions"
            if use_alternate:
                from google.genai import types

                content = models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        http_options=types.HttpOptions(timeout=math.floor(timeout * 1000)),
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    ),
                )
            else:
                interaction = client.interactions.create(**request_kwargs)
        except ProviderError:
            raise
        except Exception as exc:
            details = _exception_diagnostics(exc)
            error = _classify_gemini_exception(exc, details)
            error.provider_endpoint = endpoint
            error.diagnostics = {**details, "elapsed_ms": round((time.perf_counter() - start) * 1000.0, 2)}
            raise error from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if use_alternate:
            candidate = next(iter(content.candidates or ()), None)
            finish_reason = getattr(candidate, "finish_reason", None)
            status = "completed" if finish_reason == "STOP" else (finish_reason or "incomplete")
            text = (content.text or "").strip() if status == "completed" else ""
            usage = content.usage_metadata
            input_tokens = getattr(usage, "prompt_token_count", None)
            output_tokens = getattr(usage, "candidates_token_count", None)
            thought_tokens = getattr(usage, "thoughts_token_count", None)
            total_tokens = getattr(usage, "total_token_count", None)
            actual_model = content.model_version or model_name
            request_metadata = {"response_id": content.response_id}
        else:
            status = getattr(interaction, "status", None)
            text = (getattr(interaction, "output_text", None) or "").strip()
            usage = getattr(interaction, "usage", None)
            input_tokens = getattr(usage, "total_input_tokens", None)
            output_tokens = getattr(usage, "total_output_tokens", None)
            thought_tokens = getattr(usage, "total_thought_tokens", None)
            total_tokens = getattr(usage, "total_tokens", None)
            actual_model = getattr(interaction, "model", None) or model_name
            request_metadata = {"interaction_id": getattr(interaction, "id", None)}
        billable_output_tokens = None if output_tokens is None else output_tokens + (thought_tokens or 0)
        estimated_cost, cost_status = self.estimate_cost(actual_model, input_tokens, billable_output_tokens)
        response = ProviderResponse(
            text=text,
            provider=self.provider_name,
            model_name=actual_model,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost=estimated_cost,
            cost_status=cost_status,
            raw_metadata={
                **request_metadata,
                "provider_endpoint": endpoint,
                "status": status,
                "requested_model": model_name,
                "total_tokens": total_tokens,
                "thought_tokens": thought_tokens,
                "billable_output_tokens": billable_output_tokens,
            },
        )
        if (status is not None and status != "completed") or not text:
            incomplete = status is not None and status != "completed"
            error = ProviderError(
                "Gemini did not complete the model interaction." if incomplete else "Gemini returned an empty response.",
                error_code="incomplete_interaction" if incomplete else "empty_response",
                retryable=not incomplete,
            )
            error.response = response
            error.provider_endpoint = endpoint
            raise error
        return response
