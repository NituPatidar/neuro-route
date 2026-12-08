"""Focused tests for terminal eligibility, bounded recovery and demo reporting."""

import json
import math
from dataclasses import replace

import pytest

from backend.components.base import ComponentResult
from backend.core.budget_manager import BudgetPolicyConfig, ExecutionBudget
from backend.core.confidence import ConfidenceEvaluator
from backend.core.correction import build_correction_context
from backend.core.execution_manager import ExecutionManager
from backend.providers.base import ProviderError, ProviderResponse, ProviderTimeoutError
from backend.services.benchmark_service import evaluate_answer_correctness
from scripts.run_benchmark import offline_registry


@pytest.fixture
def manager(temp_config, temp_repo):
    return ExecutionManager(config=temp_config, registry=offline_registry(temp_config), repository=temp_repo)


def answer_with(manager, monkeypatch, handler):
    provider = manager.registry.get("fast_llm").provider

    def generate(prompt, *, model_name, **kwargs):
        return ProviderResponse(handler(model_name), provider.provider_name, model_name, 0)

    monkeypatch.setattr(provider, "generate", generate)


def test_failed_provider_fallback_is_not_a_known_incorrect_answer(manager, monkeypatch):
    def fail(_model):
        raise ProviderError("Scripted provider outage.", error_code="server_error", retryable=True)

    answer_with(manager, monkeypatch, fail)
    manager.config.max_retries = 0
    result = manager.execute_query(
        query="Design an architecture and compare its deployment trade-offs.", persist=False,
    )
    assert result["status"] == "failed"
    assert result["planned_route"][0] == "advanced_llm"
    assert [step["component_name"] for step in result["executions"]] == ["advanced_llm", "fast_llm"]
    assert result["final_error"]["code"] == "server_error"
    assert "model provider returned a server error" in result["error"]
    assert all(candidate["supporting_evidence"]["ineligibility_reason"] is None
               for candidate in result["candidate_selection"]["candidates"])


def test_both_wrong_models_recover_canonical_working_and_provenance(manager, monkeypatch):
    answer_with(manager, monkeypatch, lambda model: "Interest: 999. Total amount: 100999.")
    result = manager.execute_query(
        query="Calculate compound interest on 100000 at 12% annually, compounded monthly for 6 months. Show the formula.",
        persist=False,
    )
    assert result["status"] == "completed" and result["verification"] == "passed"
    assert result["terminal_decision"]["reason_code"] == "deterministic_recovery"
    assert result["fulfillment"] == {"status": "complete", "calculation_working": "provided"}
    assert "6,152.02" in result["answer"] and "106,152.02" in result["answer"]
    assert "Formula: A = P" in result["answer"] and "999" not in result["answer"]
    selected = next(row for row in result["candidate_selection"]["candidates"] if row["selected"])
    calculator = next(row for row in result["executions"] if row["component_name"] == "calculator")
    assert selected["supporting_evidence"]["source_invocation_id"] == calculator["metadata"]["invocation_id"]
    assert {"fast_llm", "advanced_llm"} <= set(result["route"])


def test_wrong_mixed_answer_cannot_be_replaced_by_calculator(manager, monkeypatch):
    answer_with(manager, monkeypatch, lambda model: "Result: 999. The report discusses Project Orion.")
    result = manager.execute_query(
        query="Calculate 10 + 20 and summarize the attached report.",
        attachments=[{"filename": "orion.txt", "content_text": "Project Orion has a design milestone in May."}],
        persist=False,
    )
    assert result["status"] == "failed" and result["final_error"]["code"] == "no_correct_answer"
    assert "999" not in result["answer"] and result["assessment"] is None


def test_mandatory_evidence_cannot_be_omitted_by_pipeline(manager, monkeypatch):
    route = manager.router.route
    monkeypatch.setattr(manager.router, "route", lambda *args, **kwargs: replace(
        route(*args, **kwargs), pipeline=["fast_llm", "verifier"],
    ))
    result = manager.execute_query(query="Calculate 25 * 12.", persist=False)
    assert result["final_error"]["code"] == "missing_required_evidence"
    assert not result["attempt_trace"][0]["dispatched_steps"]


def test_empty_retrieval_does_not_count_as_success(manager, monkeypatch):
    component = manager.registry.get("rag_pipeline")
    monkeypatch.setattr(component, "execute", lambda _: ComponentResult(
        "rag_pipeline", "completed", "", 0, metadata={"retrieved_chunks": [{"text": " "}]},
    ))
    result = manager.execute_query(
        query="Summarize the attached report.",
        attachments=[{"filename": "x.txt", "content_text": "Report content."}], persist=False,
    )
    assert result["final_error"]["code"] == "missing_required_evidence"
    assert result["route"] == [] and result["attempt_trace"][0]["dispatched_steps"] == ["rag_pipeline"]


def test_good_earlier_answer_survives_later_provider_timeout(manager, monkeypatch):
    def handler(model):
        if model == manager.config.gemini_advanced_model:
            raise ProviderTimeoutError("Scripted timeout.")
        return "Result: 360."

    answer_with(manager, monkeypatch, handler)
    manager.confidence_evaluator.confidence_threshold = 0.98
    result = manager.execute_query(query="What is 15% of 2400?", persist=False)
    assert result["status"] == "completed" and result["verification"] == "passed"
    assert result["candidate_selection"]["selected_model_tier"] == "fast_llm"
    assert result["execution_warnings"] and result["final_error"] is None


def test_model_specific_pre_dispatch_unavailability_uses_distinct_fallback(manager, monkeypatch):
    original_route = manager.router.route
    fast = manager.registry.get("fast_llm")

    def mark_offline_after_route(*args, **kwargs):
        decision = original_route(*args, **kwargs)
        monkeypatch.setattr(fast, "is_available", lambda: (False, "Scripted model outage."))
        return decision

    monkeypatch.setattr(manager.router, "route", mark_offline_after_route)
    answer_with(manager, monkeypatch, lambda model: "Tokyo is the capital of Japan.")
    result = manager.execute_query(query="What is the capital of Japan?", persist=False)
    assert result["status"] == "completed" and result["escalation_count"] == 1
    assert result["attempt_trace"][0]["dispatched_steps"] == []
    assert "advanced_llm" in result["attempt_trace"][1]["dispatched_steps"]
    assert result["execution_warnings"][0]["code"] == "component_unavailable"


@pytest.mark.parametrize("verdict", [None, "", 17, "unknown", "UNCERTAIN", "MALFORMED"])
def test_explicit_invalid_verdict_is_not_legacy_success(verdict):
    evaluation = ConfidenceEvaluator().evaluate(
        query_type="COMPLEX_REASONING", answer="An explanation.", used_model_tier="advanced_llm",
        verification_required=True,
        verifier_metadata={"verification_status": "passed", "signals": {
            "llm_verifier_completed": True, "llm_verifier_passed": True, "llm_verifier_verdict": verdict,
        }},
    )
    assert evaluation.verification_status != "passed"
    assert "llm_assisted_verification" not in evaluation.evidence_categories_used


def test_corrective_feedback_retains_critical_expected_value():
    feedback = build_correction_context(
        previous_candidate_id="draft", previous_answer="Old draft",
        verification_status="failed", confidence_score=0.3,
        verifier_metadata={"issues": ["Missing explanation."] * 8 + ["Wrong numerical conclusion (350 vs expected 360)."],
                           "signals": {"math_match": False}},
    )
    assert "350 vs expected 360" in feedback.verification_issues[0]
    assert feedback.issues_truncated and len(feedback.verification_issues) == 6


def test_nonfinite_budget_is_rejected_and_tight_optional_reserve_preserved():
    with pytest.raises(ValueError):
        BudgetPolicyConfig(complex_verification_reserve_seconds=math.inf)
    with pytest.raises(ValueError):
        ExecutionBudget(max_execution_time_seconds=math.nan)
    budget = ExecutionBudget(max_execution_time_seconds=1, clock=lambda: 0)
    allocation = budget.allocate_step_timeout(
        component_name="advanced_llm", component_timeout_seconds=1, query_type="COMPLEX_REASONING",
        is_baseline=False, is_primary_attempt=False, has_alternative_model=False,
        verification_pending=True, requires_llm_verification=True, preserve_verification_reserve=True,
    )
    assert not allocation.sufficient_for_call


def test_benchmark_checks_financial_roles_and_leaves_missing_criteria_unscored():
    fixture = {"expected_answer": "Interest=10, Total=110", "evaluation_criteria": {"expected_numbers": [10, 110]}}
    assert evaluate_answer_correctness(query_item=fixture, actual_answer="Interest: 10. Total amount: 110.", status="completed") == (1, "financial_result_roles")
    assert evaluate_answer_correctness(query_item=fixture, actual_answer="Interest: 110. Total amount: 10.", status="completed") == (0, "financial_result_roles")
    assert evaluate_answer_correctness(query_item={}, actual_answer="No rubric.", status="completed") == (None, "unverified_criteria")
    json.dumps(fixture, allow_nan=False)
