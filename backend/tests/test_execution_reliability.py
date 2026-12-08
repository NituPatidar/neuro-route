"""Phase 1 execution reliability regression tests (budget, timeout, fallback, traces, honest failure)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai._interactions_errors import AuthenticationError, BadRequestError

from backend.components.fast_llm import FastLLMComponent
from backend.components.registry import ComponentRegistry
from backend.config import Config
from backend.core.budget_manager import BudgetPolicyConfig, ExecutionBudget
from backend.core.execution_manager import ExecutionManager
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository
from backend.providers.base import (
    ModelProvider,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponse,
    ProviderTimeoutError,
)
from backend.providers.gemini_provider import GeminiProvider
from backend.services.cost_tracker import CostTracker


class FakeClock:
    """Deterministic controllable clock replacing time.sleep in unit tests."""

    def __init__(self, initial: float = 0.0) -> None:
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


class ScriptedProvider(ModelProvider):
    """Mock ModelProvider recording exact timeout_seconds and executing scripted outcomes."""

    provider_name = "gemini"

    def __init__(self, cost_tracker: CostTracker, handler) -> None:
        self.cost_tracker = cost_tracker
        self.handler = handler
        self.calls: list[dict] = []

    def is_configured(self) -> bool:
        return True

    def estimate_cost(self, model_name: str, input_tokens: int | None, output_tokens: int | None):
        return self.cost_tracker.calculate_cost(model_name, input_tokens, output_tokens)

    def generate(
        self,
        prompt: str,
        *,
        model_name: str,
        system_instruction: str | None = None,
        timeout_seconds: float | None = None,
        **kwargs,
    ) -> ProviderResponse:
        call_info = {
            "call_index": len(self.calls) + 1,
            "model_name": model_name,
            "timeout_seconds": timeout_seconds,
            "prompt": prompt,
            "system_instruction": system_instruction,
        }
        self.calls.append(call_info)
        return self.handler(call_info, self.cost_tracker)


def _make_env(tmp_path, handler, **cfg_overrides):
    db_file = tmp_path / "reliability.db"
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    policy_path = Path(__file__).resolve().parent.parent / "routing_policy.yaml"
    clock = FakeClock(0.0)

    defaults = dict(
        database_url=f"sqlite:///{db_file}",
        gemini_api_key="test-key",
        gemini_fast_model="gemini-3.5-flash-lite",
        gemini_advanced_model="gemini-4-hydrogen",
        pricing_config_path=pricing_path,
        routing_policy_path=policy_path,
        max_execution_time_seconds=30,
        max_retries=1,
        max_escalations=2,
        min_provider_timeout_seconds=0.5,
    )
    defaults.update(cfg_overrides)
    cfg = Config(**defaults)

    db = DatabaseManager(cfg.sqlite_path)
    db.initialize()
    repo = RequestRepository(db)
    tracker = CostTracker(pricing_path)
    provider = ScriptedProvider(tracker, handler)
    registry = ComponentRegistry.from_config(cfg, provider)
    registry.get("rag_pipeline").prefer_sentence_transformers = False
    manager = ExecutionManager(config=cfg, registry=registry, repository=repo, clock=clock)
    return manager, repo, registry, provider, clock


def _ok_resp(tracker: CostTracker, model: str, text: str, in_tok: int = 50, out_tok: int = 20, latency_ms: float = 120.0):
    cost, status = tracker.calculate_cost(model, in_tok, out_tok)
    return ProviderResponse(
        text=text,
        provider="gemini",
        model_name=model,
        latency_ms=latency_ms,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=in_tok + out_tok,
        estimated_cost=cost,
        cost_status=status,
        raw_metadata={"interaction_id": "mock_int"},
    )


@pytest.mark.parametrize("primary, retry, model, has_alternative", [
    pytest.param(True, True, "advanced_llm", True, id="primary-retry"),
    pytest.param(True, False, "advanced_llm", True, id="first-attempt"),
    pytest.param(False, False, "advanced_llm", False, id="escalation"),
    pytest.param(False, False, "fast_llm", False, id="fallback"),
])
def test_complex_allocation_with_11_68_seconds_remaining(primary, retry, model, has_alternative):
    clock = FakeClock()
    budget = ExecutionBudget(max_execution_time_seconds=30, clock=clock)
    clock.advance(18.32)
    allocation = budget.allocate_step_timeout(
        component_name=model, component_timeout_seconds=30, query_type="COMPLEX_REASONING",
        is_baseline=False, is_primary_attempt=primary, is_retry=retry, has_alternative_model=has_alternative,
        verification_pending=True, requires_llm_verification=True, policy=BudgetPolicyConfig(),
    )
    assert allocation.sufficient_for_call
    assert allocation.timeout_seconds == pytest.approx(6.68)
    assert allocation.reserved_for_fallback_seconds == 0.0
    assert allocation.reserved_for_verification_seconds == 5.0


@pytest.mark.parametrize("mandatory, expected", [(False, 0.50003), (True, 0.0)])
def test_tight_primary_releases_only_optional_verification(mandatory, expected):
    budget = ExecutionBudget(max_execution_time_seconds=0.50003, clock=FakeClock())
    allocation = budget.allocate_step_timeout(
        component_name="advanced_llm", component_timeout_seconds=30, query_type="COMPLEX_REASONING",
        is_baseline=False, is_primary_attempt=True, is_retry=True, has_alternative_model=True,
        verification_pending=True, requires_llm_verification=True, preserve_verification_reserve=mandatory,
    )
    assert allocation.sufficient_for_call is (not mandatory)
    assert allocation.timeout_seconds == expected
    assert allocation.reserved_for_fallback_seconds == 0.0
    assert allocation.reserved_for_verification_seconds == (5.0 if mandatory else 0.0)


@pytest.mark.parametrize("error_code, next_tier, retries", [
    ("timeout", "gemini-3.5-flash-lite", 0),
    ("server_error", "gemini-4-hydrogen", 1),
])
def test_slow_advanced_attempt_leaves_time_for_generation_and_verifier(tmp_path, error_code, next_tier, retries):
    def handler(call, tracker):
        if call["call_index"] == 1:
            clock.advance(18.32)
            raise ProviderError("Scripted provider failure.", error_code, retryable=True)
        if call["call_index"] == 2:
            clock.advance(call["timeout_seconds"])
            text = "Microservices scale independently. Modular monoliths require less deployment coordination."
        else:
            text = "PASS: Valid comparison."
        return _ok_resp(tracker, call["model_name"], text)

    manager, _repo, _reg, provider, clock = _make_env(tmp_path, handler, retry_backoff_base_seconds=0)
    result = manager.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and explain which is better."
    )
    assert (result["status"], result["verification"], result["retry_count"], result["escalation_count"]) == (
        "completed", "passed", retries, 1 - retries,
    )
    assert [c["model_name"] for c in provider.calls] == ["gemini-4-hydrogen", next_tier, "gemini-3.5-flash-lite"]
    assert [c["timeout_seconds"] for c in provider.calls] == pytest.approx([18, 6.68, 5])
    assert result["executions"][0]["error_message"] == f"advanced_llm reported {error_code}."
    if error_code == "timeout":
        assert "Retry skipped to give the fallback model" in result["executions"][0]["metadata"]["retry_refused_reason"]


def test_budget_skip_reports_no_dispatch_and_leaves_breaker_closed(tmp_path):
    def unexpected_provider_call(call, tracker):
        pytest.fail("Skipped call reached the provider.")

    manager, repo, _reg, provider, clock = _make_env(tmp_path, unexpected_provider_call, model_failure_threshold=1)
    original_estimate = manager.classifier.estimate

    def slow_estimate(query, attachments):
        clock.advance(26)
        return original_estimate(query, attachments)

    manager.classifier.estimate = slow_estimate
    result = manager.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and explain which is better."
    )
    assert result["status"] == "failed"
    assert not provider.calls
    assert result["final_error"]["code"] == "budget_timeout"
    assert result["final_error"]["category"] == "budget_exhausted"
    assert "advanced_llm was not called" in result["final_error"]["message"]
    trace = repo.get_request_trace(result["request_id"])
    step, = trace["executions"]
    assert step["metadata"]["provider_dispatched"] is False
    assert "verification_reserve=5.00s" in step["error_message"]
    assert manager.model_availability.snapshot("gemini", "gemini-4-hydrogen") == {
        "state": "closed", "consecutive_failures": 0, "cooldown_remaining_seconds": 0.0,
    }


def test_timeout_recalculation_before_retries(tmp_path):
    clock_ref: list[FakeClock] = []

    def handler(call, tracker):
        if call["call_index"] == 1:
            clock_ref[0].advance(9.0)
            raise ProviderRateLimitError("429 RESOURCE_EXHAUSTED")
        return _ok_resp(tracker, call["model_name"], "Supervised learning uses labeled examples.")

    manager, _repo, _reg, provider, clock = _make_env(tmp_path, handler)
    clock_ref.append(clock)

    res = manager.execute_query(query="What is supervised learning?")
    assert res["status"] == "completed"
    assert res["retry_count"] == 1
    assert len(provider.calls) == 2
    first_timeout = provider.calls[0]["timeout_seconds"]
    retry_timeout = provider.calls[1]["timeout_seconds"]
    assert retry_timeout < first_timeout
    assert retry_timeout <= 30.0 - 9.0


def test_retry_refusal_when_insufficient_time_remains(tmp_path):
    clock_ref: list[FakeClock] = []

    def handler(call, tracker):
        clock_ref[0].advance(29.8)  # only 0.2s left (< 0.5s minimum)
        raise ProviderRateLimitError("429 rate limit")

    manager, repo, _reg, provider, clock = _make_env(tmp_path, handler, max_retries=1)
    clock_ref.append(clock)

    res = manager.execute_query(query="What is supervised learning?")
    assert res["status"] == "failed"
    assert res["retry_count"] == 0
    assert res["escalation_count"] == 0
    assert len(provider.calls) == 1

    trace = repo.get_request_trace(res["request_id"])
    assert trace is not None
    assert "retry_refused_reason" in trace["executions"][0]["metadata"]


def test_component_timeout_bounded_by_remaining_request_time(tmp_path):
    # 1) Remaining budget < 1.0s must NOT be floored up to 1.0s
    def handler(call, tracker):
        return _ok_resp(tracker, call["model_name"], "Supervised learning uses labeled data.")

    manager, _repo, registry, provider, clock = _make_env(tmp_path, handler, max_execution_time_seconds=30)
    orig_estimate = manager.classifier.estimate

    def slow_estimate(query, attachments=None):
        clock.advance(29.2)  # 0.8s remaining after request started
        return orig_estimate(query, attachments)

    manager.classifier.estimate = slow_estimate

    res = manager.execute_query(query="What is supervised learning?", force_baseline=True)
    assert res["status"] == "completed"
    assert abs(provider.calls[0]["timeout_seconds"] - 0.8) < 1e-3

    # 2) Component-specific timeout cap (5.0s) must be respected even when 25.0s remain
    tracker = CostTracker(Path(__file__).resolve().parent.parent / "pricing.yaml")
    fast_comp = FastLLMComponent(provider=provider, model_name="gemini-3.5-flash-lite", timeout_seconds=5.0)
    out = fast_comp.execute({"query": "Hello", "timeout_seconds": 25.0})
    assert out.status == "completed"
    assert provider.calls[-1]["timeout_seconds"] == 5.0


def test_verification_time_reservation_and_unused_primary_time_transfer(tmp_path):
    clock_ref: list[FakeClock] = []

    def handler(call, tracker):
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            return _ok_resp(tracker, model, "PASS: Thorough comparison.")
        clock_ref[0].advance(2.5)
        return _ok_resp(tracker, model, "Detailed comparison of microservices and modular monoliths with trade-offs.")

    manager, _repo, registry, provider, clock = _make_env(tmp_path, handler)
    clock_ref.append(clock)

    res = manager.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and explain which is better."
    )
    assert res["status"] == "completed"
    assert len(provider.calls) == 2
    # Primary complex inference capped at 18s (reserving 7s fallback + 5s verification)
    assert provider.calls[0]["model_name"] == "gemini-4-hydrogen"
    assert provider.calls[0]["timeout_seconds"] == 18.0
    # Primary finished in 2.5s -> 27.5s remained -> verifier receives up to verifier_timeout_seconds (20.0s)
    assert provider.calls[1]["timeout_seconds"] == 20.0

    # Also verify no unnecessary 7s fallback reservation when fast_llm is unavailable
    provider.calls.clear()
    clock2 = FakeClock(0.0)
    clock_ref[0] = clock2
    registry._components.pop("fast_llm")
    manager2 = ExecutionManager(config=manager.config, registry=registry, repository=manager.repository, clock=clock2)
    res2 = manager2.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and explain which is better."
    )
    assert res2["status"] == "completed"
    # 30 - 5 (verification) = 25s (no 7s fallback reserve)
    assert provider.calls[0]["timeout_seconds"] == 25.0


def test_advanced_model_transient_failure_falls_back_to_fast_model(tmp_path):
    def handler(call, tracker):
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            return _ok_resp(tracker, model, "PASS: Valid response.")
        if model == "gemini-4-hydrogen":
            raise ProviderError("503 UNAVAILABLE", error_code="server_error", retryable=True)
        return _ok_resp(tracker, model, "Fallback comparison of microservices and modular monoliths.")

    manager, repo, _reg, provider, _clock = _make_env(tmp_path, handler, max_retries=0)
    res = manager.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and explain which is better."
    )

    assert res["status"] == "completed"
    assert res["escalation_count"] == 1
    assert res["escalation_history"][0]["decision_type"] == "fallback"
    assert res["escalation_history"][0]["failure_category"] == "operational_provider_failure"
    assert res["escalation_history"][0]["trigger_error_code"] == "server_error"
    assert "fast_llm" in res["route"]
    assert "advanced_llm" not in res["route"]

    trace = repo.get_request_trace(res["request_id"])
    assert trace is not None
    assert trace["executions"][0]["component_name"] == "advanced_llm"
    assert trace["executions"][0]["status"] == "failed"
    assert trace["executions"][0]["error_code"] == "server_error"
    assert trace["executions"][1]["component_name"] == "fast_llm"
    assert trace["executions"][1]["status"] == "completed"
    assert trace["executions"][1]["metadata"]["transition_event"]["decision_type"] == "fallback"


def test_advanced_model_timeout_followed_by_budget_aware_fallback(tmp_path):
    clock_ref: list[FakeClock] = []

    def handler(call, tracker):
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            return _ok_resp(tracker, model, "PASS: Verified fallback output.")
        if model == "gemini-4-hydrogen":
            clock_ref[0].advance(18.0)
            raise ProviderTimeoutError("Timed out after 18s")
        clock_ref[0].advance(2.0)
        return _ok_resp(tracker, model, "Fast fallback answer comparing both methodologies.")

    manager, _repo, _reg, provider, clock = _make_env(tmp_path, handler, max_retries=1, max_escalations=1)
    clock_ref.append(clock)

    res = manager.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and explain which is better."
    )
    assert res["status"] == "completed"
    assert res["retry_count"] == 0  # did NOT steal fallback reserve to retry timed-out advanced_llm
    assert res["escalation_count"] == 1
    assert provider.calls[0]["model_name"] == "gemini-4-hydrogen"
    assert provider.calls[0]["timeout_seconds"] == 18.0
    # After 18s elapsed, 12s remains -> 5s verification reserve leaves 7s for fast_llm fallback
    assert provider.calls[1]["model_name"] == "gemini-3.5-flash-lite"
    assert provider.calls[1]["timeout_seconds"] == 7.0
    # Fast fallback took 2s -> 10s remains for verifier
    assert provider.calls[2]["timeout_seconds"] == 10.0


def test_non_retryable_provider_failure_no_unnecessary_calls(tmp_path):
    # 1) Verify real SDK error classification on GeminiProvider
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    tracker = CostTracker(pricing_path)

    class AuthFailInteractions:
        def create(self, **kwargs):
            fake_req = SimpleNamespace()
            fake_resp = SimpleNamespace(status_code=401, request=fake_req)
            raise AuthenticationError("Invalid API key", response=fake_resp, body={"error": {"status": "UNAUTHENTICATED"}})

    gem = GeminiProvider(api_key="bad-key", cost_tracker=tracker, client=SimpleNamespace(interactions=AuthFailInteractions()))
    try:
        gem.generate("hi", model_name="gemini-3.5-flash-lite")
        assert False, "Expected ProviderError"
    except ProviderError as exc:
        assert exc.error_code == "invalid_credentials"
        assert exc.retryable is False

    class BadReqInteractions:
        def create(self, **kwargs):
            fake_req = SimpleNamespace()
            fake_resp = SimpleNamespace(status_code=400, request=fake_req)
            raise BadRequestError("Bad prompt", response=fake_resp, body={"error": {"status": "INVALID_ARGUMENT"}})

    gem_bad = GeminiProvider(api_key="k", cost_tracker=tracker, client=SimpleNamespace(interactions=BadReqInteractions()))
    try:
        gem_bad.generate("hi", model_name="gemini-3.5-flash-lite")
        assert False, "Expected ProviderError"
    except ProviderError as exc:
        assert exc.error_code == "bad_request"
        assert exc.retryable is False

    # 2) Verify ExecutionManager makes only 1 call (no retry, no model fallback) on non-retryable error
    def handler(call, _tracker):
        raise ProviderError("Invalid API key", error_code="invalid_credentials", retryable=False)

    manager, _repo, _reg, provider, _clock = _make_env(tmp_path, handler, max_retries=1, max_escalations=2)
    res = manager.execute_query(query="What is supervised learning?")
    assert res["status"] == "failed"
    assert res["retry_count"] == 0
    assert res["escalation_count"] == 0
    assert len(provider.calls) == 1
    assert res["executions"][0]["error_code"] == "invalid_credentials"
    assert res["executions"][0]["metadata"]["retryable"] is False


def test_exhausted_execution_budget_stops_without_provider_calls(tmp_path):
    def handler(call, tracker):
        return _ok_resp(tracker, call["model_name"], "Should never be called")

    manager, _repo, _reg, provider, clock = _make_env(tmp_path, handler, max_execution_time_seconds=30)
    orig_estimate = manager.classifier.estimate

    def exhausted_estimate(query, attachments=None):
        clock.advance(30.5)  # budget exhausted before component invocation
        return orig_estimate(query, attachments)

    manager.classifier.estimate = exhausted_estimate

    res = manager.execute_query(query="What is supervised learning?")
    assert res["status"] == "failed"
    assert len(provider.calls) == 0
    assert res["executions"][0]["error_code"] == "budget_timeout"
    assert "Unable to complete" in res["answer"]


def test_complete_execution_trace_contains_failures_and_retries(tmp_path):
    def handler(call, tracker):
        if call["call_index"] == 1:
            raise ProviderRateLimitError("429 temporary rate limit")
        return _ok_resp(tracker, call["model_name"], "Supervised learning learns from labeled data.", in_tok=60, out_tok=25)

    manager, repo, _reg, _provider, _clock = _make_env(tmp_path, handler, max_retries=1)
    res = manager.execute_query(query="What is supervised learning?")

    assert res["status"] == "completed"
    assert res["retry_count"] == 1
    execs = res["executions"]
    # Attempt 1 (failed), Attempt 2 retry (completed), Verifier (completed)
    assert len(execs) == 3
    assert [e["execution_order"] for e in execs] == [1, 2, 3]
    assert execs[0]["component_name"] == "fast_llm"
    assert execs[0]["status"] == "failed"
    assert execs[0]["error_code"] == "rate_limit"
    assert execs[0]["metadata"]["retryable"] is True
    assert execs[0]["estimated_cost"] is None
    assert execs[0]["cost_status"] == "unavailable"

    assert execs[1]["component_name"] == "fast_llm"
    assert execs[1]["status"] == "completed"
    assert execs[1]["metadata"]["is_retry"] is True
    assert execs[1]["estimated_cost"] > 0
    assert res["estimated_cost"] == execs[1]["estimated_cost"]
    assert res["total_input_tokens"] == 60
    assert res["total_output_tokens"] == 25

    trace = repo.get_request_trace(res["request_id"])
    assert trace is not None
    assert len(trace["executions"]) == 3
    assert trace["executions"][0]["status"] == "failed"
    assert trace["executions"][1]["status"] == "completed"


def test_prevents_circular_escalation_and_fallback(tmp_path):
    # Case A: advanced_llm fails operationally -> fallback to fast_llm -> fast_llm produces weak/failing answer -> must NOT return to advanced_llm
    def handler_a(call, tracker):
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            return _ok_resp(tracker, model, "FAIL: Missing trade-offs.")
        if model == "gemini-4-hydrogen":
            raise ProviderError("503 unavailable", error_code="server_error", retryable=True)
        return _ok_resp(tracker, model, "Brief answer.")

    manager_a, _repo, _reg, provider_a, _clock = _make_env(tmp_path / "a", handler_a, max_retries=0, max_escalations=2)
    res_a = manager_a.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and explain which is better."
    )
    assert res_a["status"] == "failed"
    assert res_a["final_error"]["code"] == "no_correct_answer"
    assert res_a["escalation_count"] == 1
    # Only 1 advanced_llm failure + 1 fast_llm generation + 1 verifier (no bounce back to advanced_llm)
    assert [c["model_name"] for c in provider_a.calls].count("gemini-4-hydrogen") == 1

    # Case B: fast_llm returns wrong math -> escalates to advanced_llm -> advanced_llm fails operationally -> must NOT bounce back to fast_llm
    def handler_b(call, tracker):
        model = call["model_name"]
        if model == "gemini-3.5-flash-lite":
            return _ok_resp(tracker, model, "15% of 2400 is roughly 999.")
        raise ProviderError("503 unavailable", error_code="server_error", retryable=True)

    manager_b, _repo_b, _reg_b, provider_b, _clock_b = _make_env(tmp_path / "b", handler_b, max_retries=0, max_escalations=2)
    res_b = manager_b.execute_query(query="What is 15% of 2400?")
    assert res_b["escalation_count"] == 1
    assert [c["model_name"] for c in provider_b.calls] == ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]


def test_deterministic_recovery_keeps_its_own_assessment(tmp_path):
    def handler(call, tracker):
        model = call["model_name"]
        if model == "gemini-3.5-flash-lite":
            # Passes query check but misses exact numeric check -> verification failed, confidence ~0.45, triggers escalation
            return _ok_resp(tracker, model, "15% of 2400 is approximately 350.")
        raise ProviderError("503 overload", error_code="server_error", retryable=True)

    manager, _repo, _reg, _provider, _clock = _make_env(tmp_path, handler, max_retries=0, max_escalations=1)
    res = manager.execute_query(query="What is 15% of 2400?")

    assert res["status"] == "completed"
    assert "360" in res["answer"] and "350" not in res["answer"]
    assert res["terminal_decision"]["reason_code"] == "deterministic_recovery"
    assert res["confidence"] > 0.0
    assert res["confidence_method"] == "heuristic_deterministic_tool"
    assert "No answer was produced" not in res["confidence_explanation"]
    assert res["verification"] == "passed"


def test_empty_provider_response_and_incomplete_verification(tmp_path):
    # 1) Whitespace-only provider response is never treated as completed
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    tracker = CostTracker(pricing_path)

    class WhitespaceInteractions:
        def create(self, **kwargs):
            return SimpleNamespace(id="x", status="completed", output_text="   \n\t  ", usage=None)

    gem = GeminiProvider(api_key="k", cost_tracker=tracker, client=SimpleNamespace(interactions=WhitespaceInteractions()))
    try:
        gem.generate("hi", model_name="gemini-3.5-flash-lite")
        assert False, "Expected empty_response ProviderError"
    except ProviderError as exc:
        assert exc.error_code == "empty_response"

    # 2) All attempts returning empty output fail honestly
    def empty_handler(call, _tracker):
        return ProviderResponse(
            text="   ",
            provider="gemini",
            model_name=call["model_name"],
            latency_ms=10.0,
            input_tokens=10,
            output_tokens=0,
            cost_status="unavailable",
        )

    manager_empty, _r1, _reg1, _p1, _c1 = _make_env(tmp_path / "empty", empty_handler, max_retries=0, max_escalations=1)
    res_empty = manager_empty.execute_query(query="What is supervised learning?")
    assert res_empty["status"] == "failed"
    assert "Unable to complete" in res_empty["answer"]

    # 3) Fallback answer when required LLM verification fails must NOT report verification="passed"
    def partial_ver_handler(call, tracker):
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            raise ProviderTimeoutError("Verifier timed out")
        if model == "gemini-4-hydrogen":
            raise ProviderError("503 unavailable", error_code="server_error", retryable=True)
        return _ok_resp(tracker, model, "Fallback comparison of microservices and modular monoliths with trade-offs.")

    manager_pv, _r2, _reg2, _p2, _c2 = _make_env(tmp_path / "pv", partial_ver_handler, max_retries=0, max_escalations=1)
    res_pv = manager_pv.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and explain which is better."
    )
    assert res_pv["status"] == "failed"
    assert res_pv["unknown_cost_calls"] == 2  # Hydrogen error and verifier timeout.
    assert res_pv["estimated_cost"] > 0  # Only the successful generation has a known estimate.
    assert res_pv["cost_complete"] is False
    assert res_pv["candidate_selection"]["candidates"][-1]["supporting_evidence"]["ineligibility_reason"] == (
        "fallback_verification_incomplete"
    )


def test_baseline_execution_and_advanced_quality_corrective_escalation(tmp_path):
    # 1) Baseline does not reserve fallback/verification time and does not fall back on failure
    def fail_adv_handler(call, tracker):
        if call["model_name"] == "gemini-4-hydrogen":
            raise ProviderError("503 unavailable", error_code="server_error", retryable=True)
        return _ok_resp(tracker, call["model_name"], "Fast answer.")

    manager_base, _r1, _reg1, provider_base, _c1 = _make_env(tmp_path / "base", fail_adv_handler, max_retries=0)
    res_base = manager_base.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and explain which is better.",
        force_baseline=True,
    )
    assert res_base["status"] == "failed"
    assert res_base["escalation_count"] == 0
    assert res_base["escalation_history"] == []
    assert provider_base.calls[0]["timeout_seconds"] == 30.0
    assert [c["model_name"] for c in provider_base.calls] == ["gemini-4-hydrogen"]

    # 2) Adaptive advanced_llm quality failure retains bounded corrective escalation (1 attempt)
    adv_attempts = 0

    def corrective_handler(call, tracker):
        nonlocal adv_attempts
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            if adv_attempts == 1:
                return _ok_resp(tracker, model, "FAIL: Missed methodology recommendation.")
            return _ok_resp(tracker, model, "PASS: Complete comparison and recommendation.")
        adv_attempts += 1
        if adv_attempts == 1:
            return _ok_resp(tracker, model, "Initial partial comparison.")
        return _ok_resp(tracker, model, "Comprehensive comparison and clear methodology recommendation.")

    manager_corr, _r2, _reg2, _p2, _c2 = _make_env(tmp_path / "corr", corrective_handler, max_retries=0, max_escalations=1)
    res_corr = manager_corr.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and recommend one."
    )
    assert res_corr["status"] == "completed"
    assert res_corr["escalation_count"] == 1
    assert res_corr["escalation_history"][0]["decision_type"] == "corrective_escalation"
    assert res_corr["verification"] == "passed"
    assert "Comprehensive comparison" in res_corr["answer"]


def test_hydrogen_cooldown_fixed_baseline_and_recovery(tmp_path, monkeypatch):
    advanced = "gemini-4-hydrogen"
    healthy = False

    def handler(call, tracker):
        model = call["model_name"]
        if call["prompt"].startswith("Evaluate whether"):
            assert "arbitrary thresholds" in call["prompt"]
            return _ok_resp(tracker, model, "PASS\nAddressed supplied requirements.")
        assert "invented figures" in call["prompt"]
        if model == advanced and not healthy:
            raise ProviderError("503 UNAVAILABLE", "server_error", True)
        return _ok_resp(tracker, model, "Compare trade-offs of both architectures and recommend a modular monolith.")

    manager, repo, _registry, provider, clock = _make_env(tmp_path, handler, model_cooldown_seconds=12)
    monkeypatch.setattr("backend.core.execution_manager.time.sleep", clock.advance)
    monkeypatch.setattr("backend.core.execution_manager.random.uniform", lambda low, high: high)
    query = "Compare and recommend microservices vs modular monoliths, explaining the trade-offs of both architectures."

    first = manager.execute_query(query=query)
    assert first["status"] == "completed"
    assert first["retry_count"] == 1
    assert first["unknown_cost_calls"] == 2 and first["cost_complete"] is False
    first_trace = repo.get_request_trace(first["request_id"])["executions"]
    assert first_trace[1]["metadata"]["retry_backoff_seconds"] == 0.25
    assert first_trace[1]["metadata"]["model_availability"]["after"]["state"] == "open"

    provider.calls.clear()
    second = manager.execute_query(query=query)
    assert second["status"] == "completed" and second["cost_complete"]
    assert second["unknown_cost_calls"] == 0 and second["retry_count"] == 0
    assert second["escalation_history"][0]["trigger_error_code"] == "model_cooldown"
    second_trace = repo.get_request_trace(second["request_id"])["executions"]
    assert second_trace[0]["metadata"]["model_availability"]["decision"] == "skip"
    assert "invocation_id" not in second_trace[0]["metadata"]
    assert all(call["model_name"] != advanced for call in provider.calls)

    provider.calls.clear()
    healthy = True
    fixed = manager.execute_query(query=query, force_baseline=True)
    assert [call["model_name"] for call in provider.calls] == [advanced]
    assert fixed["availability_policy"] == "fixed_route"
    assert manager._availability_snapshot("advanced_llm")["state"] == "open"

    clock.advance(12)
    recovered = manager.execute_query(query=query)
    assert recovered["candidate_selection"]["selected_model_tier"] == "advanced_llm"
    probe = repo.get_request_trace(recovered["request_id"])["executions"][0]["metadata"]["model_availability"]
    assert probe["decision"] == "probe" and probe["after"]["state"] == "closed"


def test_fallback_rejects_material_defect(tmp_path):
    def handler(call, tracker):
        model = call["model_name"]
        if model == "gemini-4-hydrogen":
            raise ProviderError("503 UNAVAILABLE", "server_error", True)
        if call["prompt"].startswith("Evaluate whether"):
            return _ok_resp(tracker, model, "FAIL\nThe answer invents a staffing threshold and omits security.")
        return _ok_resp(tracker, model, "Always switch to microservices at 25 engineers.")

    manager, *_ = _make_env(tmp_path, handler, max_retries=0)
    result = manager.execute_query(
        query="Compare microservices and modular monoliths, explain security trade-offs and recommend an approach."
    )
    assert result["status"] == "failed"
    assert result["final_error"]["code"] == "no_correct_answer"
    assert "25 engineers" not in result["answer"]
