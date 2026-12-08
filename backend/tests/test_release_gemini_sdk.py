"""Exercise the installed Gemini SDK without an external connection."""

import json

import pytest
from google import genai
from google.genai import types

try:
    import httpx
except ImportError:
    import httpx2 as httpx

from backend.app import create_app
from backend.core.model_availability import ModelAvailability
from backend.providers.base import ProviderError
from backend.providers.gemini_provider import GeminiProvider
from backend.services.cost_tracker import CostTracker


@pytest.mark.parametrize("status", ["completed", "requires_action"])
def test_sdk_interaction_wire_contract(temp_config, status):
    requests = []
    model = temp_config.gemini_advanced_model

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={
            "id": "fixture-interaction", "status": status, "model": model,
            "continuation_token": "fixture-token",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Tokyo."}]}],
            "usage": {"total_input_tokens": 100, "total_output_tokens": 20,
                      "total_thought_tokens": 30, "total_tokens": 150},
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        with genai.Client(api_key="offline-fixture", http_options=types.HttpOptions(
            httpx_client=transport, retry_options=types.HttpRetryOptions(attempts=1),
        )) as client:
            tracker = CostTracker(temp_config.pricing_config_path)
            provider = GeminiProvider(api_key="", client=client, cost_tracker=tracker)
            if status == "completed":
                response = provider.generate("Capital of Japan?", model_name=model, timeout_seconds=0.75)
                assert response.text == "Tokyo."
                assert (response.input_tokens, response.output_tokens, response.total_tokens) == (100, 20, 150)
                assert response.raw_metadata["billable_output_tokens"] == 50
                assert response.estimated_cost == tracker.calculate_cost(model, 100, 50)[0]
                assert response.model_name == model
            else:
                with pytest.raises(ProviderError, match="did not complete") as error:
                    provider.generate("Capital of Japan?", model_name=model, timeout_seconds=0.75)
                assert error.value.error_code == "incomplete_interaction" and not error.value.retryable
                assert error.value.response.estimated_cost == tracker.calculate_cost(model, 100, 50)[0]
                assert error.value.response.input_tokens == 100

    request, = requests
    assert request.method == "POST" and request.url.path.endswith("/interactions")
    assert request.extensions["timeout"]["read"] == 0.75
    body = json.loads(request.content)
    assert body["model"] == model and body["store"] is False


@pytest.mark.parametrize("max_retries", [0, 1])
def test_provider_outage_recovery_uses_generate_content_and_verifies(temp_config, max_retries):
    requests = []
    temp_config.max_retries = max_retries
    generation_model = temp_config.gemini_advanced_model if max_retries else temp_config.gemini_fast_model

    def respond(request):
        requests.append(request)
        if request.url.path.endswith("/interactions"):
            return httpx.Response(503, json={
                "error": {"code": 503, "status": "UNAVAILABLE", "message": "Upstream deadline exceeded."},
            })
        text = (
            "Monoliths reduce deployment overhead. Microservices offer independent scaling at greater operational cost."
            if len(requests) == 2 else "PASS: The comparison covers the requested trade-offs."
        )
        return httpx.Response(200, json={
            "modelVersion": generation_model if len(requests) == 2 else temp_config.gemini_fast_model,
            "candidates": [{"finishReason": "STOP", "content": {"role": "model", "parts": [{"text": text}]}}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20,
                              "thoughtsTokenCount": 30, "totalTokenCount": 150},
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        with genai.Client(api_key="offline-fixture", http_options=types.HttpOptions(
            httpx_client=transport, retry_options=types.HttpRetryOptions(attempts=1),
        )) as client:
            provider = GeminiProvider("", CostTracker(temp_config.pricing_config_path), client=client)
            app = create_app(temp_config, provider_override=provider)
            response = app.test_client().post("/api/query", json={
                "query": "Design a deployment architecture and compare the trade-offs of monoliths and microservices.",
            })

    assert response.status_code == 200
    result = response.get_json()
    assert result["status"] == "completed" and result["verification"] == "passed"
    assert result["retry_count"] == max_retries and result["escalation_count"] == 1 - max_retries
    assert len(requests) == 3 and requests[0].url.path.endswith("/interactions")
    assert requests[1].url.path.endswith(f"/models/{generation_model}:generateContent")
    assert requests[2].url.path.endswith(f"/models/{temp_config.gemini_fast_model}:generateContent")
    assert all(0 < request.extensions["timeout"]["read"] <= 30 for request in requests[1:])
    assert [step["metadata"]["provider_endpoint"] for step in result["executions"]] == [
        "interactions", "generate_content", "generate_content",
    ]
    failure_details = result["executions"][0]["metadata"]["provider_error_details"]
    assert failure_details["http_status"] == 503 and failure_details["api_status"] == "UNAVAILABLE"
    assert "Upstream deadline exceeded" not in response.get_data(as_text=True)
    assert result["executions"][1]["metadata"]["billable_output_tokens"] == 50


@pytest.mark.parametrize("failure, expected_code, expected_count", [
    (503, "server_error", 1),
    (504, "timeout", 1),
    (httpx.PoolTimeout, "local_pool_timeout", 0),
    (httpx.LocalProtocolError, "local_sdk_error", 0),
    (httpx.ReadTimeout, "timeout", 1),
])
def test_fast_fallback_timeout_and_failure_evidence(temp_config, failure, expected_code, expected_count):
    timeouts = []
    fast = temp_config.gemini_fast_model

    def respond(request):
        timeouts.append(request.extensions["timeout"])
        if request.url.path.endswith("/interactions"):
            return httpx.Response(503, json={
                "error": {"code": 503, "status": "UNAVAILABLE", "message": "Service unavailable."},
            })
        if isinstance(failure, int):
            return httpx.Response(failure, json={"error": {
                "code": failure,
                "status": "UNAVAILABLE" if failure == 503 else "DEADLINE_EXCEEDED",
                "message": "Upstream deadline exceeded. Private fixture text.",
            }})
        raise failure("Private fixture text.", request=request)

    breaker = ModelAvailability(lambda: 0.0, 2, 30, 60)
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        with genai.Client(api_key="offline-fixture", http_options=types.HttpOptions(
            httpx_client=transport, retry_options=types.HttpRetryOptions(attempts=1),
        )) as client:
            provider = GeminiProvider("", CostTracker(temp_config.pricing_config_path), client=client)
            with pytest.raises(ProviderError) as hydrogen:
                breaker.generate(provider, "fixture", model_name=temp_config.gemini_advanced_model,
                                 timeout_seconds=17.9972)
            with pytest.raises(ProviderError) as fallback:
                breaker.generate(provider, "fixture", model_name=fast, timeout_seconds=6.2982,
                                 alternate_endpoint=True)
            with pytest.raises(ProviderError):
                breaker.generate(provider, "fixture", model_name=fast, timeout_seconds=5.8264,
                                 alternate_endpoint=True)

    assert timeouts == [dict.fromkeys(("connect", "read", "write", "pool"), value)
                        for value in (17.997, 6.298, 5.826)]
    assert hydrogen.value.error_code == "server_error"
    assert fallback.value.error_code == expected_code
    assert fallback.value.dispatched == bool(expected_count)
    diagnostics = fallback.value.diagnostics
    assert diagnostics["exception_type"] == type(fallback.value.__cause__).__name__
    assert diagnostics.get("http_status") == (failure if isinstance(failure, int) else None)
    assert "Private fixture text" not in str(fallback.value) + str(diagnostics)
    state = breaker.snapshot("gemini", fast)
    assert state["consecutive_failures"] == 2 * expected_count
    assert state["state"] == ("open" if expected_count else "closed")
