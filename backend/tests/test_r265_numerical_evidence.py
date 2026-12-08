"""R2.6.5 audit diagnostics and evidence boundary regressions."""

import pytest

from backend.components.base import ComponentResult
from backend.components.calculator import CalculatorComponent, safe_eval_math
from backend.core.classifier import ComplexityEstimator
from backend.core.confidence import ConfidenceEvaluator
from backend.core.execution_manager import ExecutionManager
from backend.providers.base import ProviderResponse
from scripts.run_benchmark import offline_registry


CLASSIFICATION_CASES = [
    ("D17", "Calculate the confidence scores for 5 AI models.", "unspecified"),
    ("D18", "Explain why 2 + 2 is used as a teaching example.", "none"),
    ("D19", "Explain how to calculate 25 * 12 without giving the answer.", "none"),
    ("D20", "Explain the formula and calculate 25 * 12.", "query"),
    ("D21", "Calculate my compound interest.", "unspecified"),
    ("D22", "Calculate the total revenue from the attached report.", "retrieval"),
    ("D23", "Calculate my compound interest and summarize the attached report.", "unspecified"),
    ("D24", "Do not calculate 25 * 12. Explain the multiplication method.", "none"),
    ("D25", "Calculate 2025 minus 2020.", "query"),
    ("D26", "On 2025-01-15, calculate 25 * 12.", "query"),
    ("D27", "Evaluate how confidence calibration differs from heuristic confidence scoring in LLM pipelines and why uncalibrated scores can mislead escalation. Focus on scenario #12.", "none"),
    ("D28", "Calculate 15% of 2400 and summarize the attached report.", "query"),
    ("D29", "What is the total revenue?", "unspecified"),
    ("D30", "Calculate the average of 10, 20 and 30.", "query"),
    ("negated-mixed", "Don't calculate 9 * 5, but compute 4 * 2.", "query"),
    ("conceptual", "Describe why 3 * 10 illustrates place value.", "none"),
    ("identifier", "Order reference is 25-12. Calculate my compound interest.", "unspecified"),
]
ATTACHMENTS = [{"filename": "finance.txt", "content_text": "The attached report lists total revenue of 300 and net revenue of 200."}]


@pytest.mark.parametrize(("case", "query", "source"), CLASSIFICATION_CASES, ids=[row[0] for row in CLASSIFICATION_CASES])
def test_intent(case, query, source):
    result = ComplexityEstimator().estimate(query, ATTACHMENTS if "attached report" in query else [])
    assert result.features["calculation_inputs_source"] == source
    assert result.requires_calculation == (source != "none")
    if case in {"D22", "D23", "D28"}:
        assert result.requires_retrieval
    if case == "D23":
        assert result.features["calculation_input_status"] == "incomplete"
    if case == "D27":
        assert result.query_type == "COMPLEX_REASONING"


CALCULATOR_CASES = [
    ("C01", "Calculate compound interest on 100000 at 12% annually, compounded monthly for 6 months.", 6152.02),
    ("C02", "Calculate compound interest for 2 accounts, each with a principal of 100000, at 12% annually for 6 months, compounded monthly.", "ambiguous_calculation_inputs"),
    ("C03", "Calculate simple interest on 100000 at -5% for 2 years.", -10000),
    ("C04", "Calculate simple interest on -100000 at 5% for 2 years.", "unsupported_calculation_domain"),
    ("C05", "Calculate simple interest on 100000 at 5% for -2 years.", "unsupported_calculation_domain"),
    ("C06", "Calculate 15% of 2400 and 20% of 500.", "unsupported_multiple_operations"),
    ("C07", "Calculate 2 + 2 and 3 * 4.", "unsupported_multiple_operations"),
    ("C08", "Calculate compound interest on 100000 at 12%. The account reference is 25-12.", "missing_calculation_inputs"),
    ("C09", "Calculate the average of 10, 20 and 30.", 20),
    ("C10", "Calculate the total of 10, 20 and 30.", 60),
    ("C11", "Calculate 2025 minus 2020.", 5),
    ("C12", "Calculate the percentage increase from 100 to 125.", 25),
    ("C13", "What is 15 percent of 2400?", 360),
    ("C14", "On 2025-01-15, calculate 25 * 12.", 300),
    ("C15", "Calculate my compound interest.", "missing_calculation_inputs"),
    ("C16", "Do not calculate 25 * 12. Explain the multiplication method.", "parse_error"),
    ("C17", "What is 12 × 8?", 96),
    ("C18", "What is 144 ÷ 12?", 12),
    ("principal-role", "Calculate simple interest for 1 account with a principal of 100000 at 5% for 2 years.", 10000),
    ("negative-percent-base", "Calculate the percentage increase from -100 to 125.", "unsupported_calculation_domain"),
    ("zero-percent-base", "Calculate the percentage increase from 0 to 125.", "unsupported_calculation_domain"),
    ("percent-decrease", "Calculate the percentage decrease from 125 to 100.", 20),
    ("percent-fraction", "Calculate 15%.", 0.15),
    ("cross-operation", "Calculate 10 percent of 500 and 4 * 5.", "unsupported_multiple_operations"),
    ("comma-operations", "Calculate 2 + 2, 3 * 4.", "unsupported_multiple_operations"),
]


@pytest.mark.parametrize(("case", "query", "expected"), CALCULATOR_CASES, ids=[row[0] for row in CALCULATOR_CASES])
def test_calculator(case, query, expected):
    result = CalculatorComponent().execute({"query": query})
    if isinstance(expected, str):
        assert result.status == "failed" and result.error_code == expected
        assert not result.output_text and not result.metadata
    else:
        assert result.status == "completed" and result.metadata["numeric_result"] == expected
    if case == "C01":
        assert result.metadata["total_amount"] == 106152.02
    if case == "C03":
        assert result.metadata["rate_percent"] == -5
        assert result.metadata["total_amount"] == 90000


@pytest.mark.parametrize(("expression", "expected"), [
    ("max(1,200)", 200), ("min(100,200)", 100), ("pow(2,100)", 2**100),
    ("1,000 + 500", 1500), ("1,000,000 + 500", 1000500), ("(1,000 + 500)", 1500),
    ("2^1001", ValueError), ("pow(2,1001)", ValueError), ("pow(1,1000000)", ValueError),
    ("1 / 0", ZeroDivisionError), ("sqrt(-1)", ValueError),
    ("max(1,000)", 1), ("1e309", ValueError),
])
def test_safe_ast(expression, expected):
    if isinstance(expected, type):
        with pytest.raises(expected):
            safe_eval_math(expression)
    else:
        assert safe_eval_math(expression) == expected


@pytest.fixture
def manager(temp_config, temp_repo):
    return ExecutionManager(config=temp_config, registry=offline_registry(temp_config), repository=temp_repo)


@pytest.mark.parametrize("failure", ["missing", "nonfinite", "wrong_operand", "wrong_text", "incomplete"])
def test_invalid_evidence_never_reaches_generation_or_reuse(manager, monkeypatch, failure):
    is_financial = failure in {"incomplete", "wrong_operand"}
    query = CALCULATOR_CASES[0][1] if is_financial else "What is 15% of 2400?"
    component = manager.registry.get("calculator")
    real_execute = component.execute

    def bad(context):
        result = real_execute(context)
        if failure == "missing":
            result.metadata = {}
        elif failure == "nonfinite":
            result.metadata["numeric_result"] = float("nan")
        elif failure == "wrong_operand":
            result.metadata["principal"] = 2.0
        elif failure == "wrong_text":
            result.output_text = "Result: 999"
        else:
            result.metadata["requested_results"] = {}
        return result

    monkeypatch.setattr(component, "execute", bad)
    result = manager.execute_query(query=query, persist=False)
    assert result["status"] == "failed" and result["assessment"] is None
    assert result["final_error"]["code"] == "invalid_deterministic_evidence"
    assert not any(row["component_name"].endswith("_llm") and row["metadata"].get("invocation_id") for row in result["executions"])
    assert all(not attempt["reused_evidence"] for attempt in result["attempt_trace"])


@pytest.mark.parametrize(("case", "error"), [
    ("D17", "missing_calculation_inputs"), ("D21", "missing_calculation_inputs"),
    ("D22", "missing_required_evidence"), ("D23", "missing_calculation_inputs"),
    ("D29", "missing_calculation_inputs"),
])
def test_clarification_avoids_inference(manager, case, error):
    query = next(text for identity, text, _ in CLASSIFICATION_CASES if identity == case)
    result = manager.execute_query(query=query, attachments=ATTACHMENTS if "attached report" in query else [], persist=False)
    assert result["final_error"]["code"] == error
    assert result["executions"] == []
    assert "Supply" in result["final_error"]["message"]


@pytest.mark.parametrize("case", ["D18", "D19", "D24", "D27"])
def test_noncomputational_requests_do_not_invoke_calculator(manager, case):
    query = next(text for identity, text, _ in CLASSIFICATION_CASES if identity == case)
    result = manager.execute_query(query=query, persist=False)
    assert "calculator" not in result["planned_route"]
    if case == "D27":
        assert result["routing"]["verification_required"]


def test_calculator_only_cannot_substitute_for_other_tasks(manager, monkeypatch):
    for tier in ("fast_llm", "advanced_llm"):
        monkeypatch.setattr(manager.registry.get(tier), "is_available", lambda: (False, "offline"))
    pure = manager.execute_query(query="Calculate the average of 10, 20 and 30.", persist=False)
    assert pure["status"] == "completed" and pure["verification"] == "passed" and "20" in pure["answer"]
    mixed = manager.execute_query(query=CLASSIFICATION_CASES[11][1], attachments=ATTACHMENTS, persist=False)
    assert mixed["status"] == "failed" and mixed["verification"] != "passed"
    explanation = manager.execute_query(query="Calculate 25 * 12 and explain how children learn multiplication.", persist=False)
    assert explanation["status"] == "failed" and explanation["verification"] != "passed"


def test_failed_retrieval_cannot_be_replaced_by_calculation(manager, monkeypatch):
    monkeypatch.setattr(manager.registry.get("rag_pipeline"), "execute",
                        lambda _: ComponentResult("rag_pipeline", "failed", "", 0, error_code="test_failure"))
    result = manager.execute_query(query=CLASSIFICATION_CASES[11][1], attachments=ATTACHMENTS, persist=False)
    assert result["status"] == "failed"
    assert any(row["component_name"] == "calculator" and row["status"] == "completed" for row in result["executions"])
    assert not any(row["component_name"].endswith("_llm") and row["metadata"].get("invocation_id") for row in result["executions"])


def test_incomplete_financial_operands_stop_before_arithmetic(manager):
    query = CALCULATOR_CASES[7][1]
    result = manager.execute_query(query=query, persist=False)
    assert result["status"] == "failed" and result["final_error"]["code"] == "missing_calculation_inputs"
    assert result["executions"] == []


def test_partial_multi_operation_cannot_become_a_candidate(manager):
    result = manager.execute_query(query=CALCULATOR_CASES[5][1], persist=False)
    assert result["status"] == "failed" and result["assessment"] is None
    assert result["final_error"]["code"] == "unsupported_multiple_operations"
    assert not any(row["component_name"].endswith("_llm") and row["metadata"].get("invocation_id") for row in result["executions"])


@pytest.mark.parametrize(("math", "rag", "expected"), [(False, True, False), (True, False, False), (True, True, True)])
def test_positive_verification_needs_both_mandatory_tools(math, rag, expected):
    assessment = ConfidenceEvaluator().evaluate(
        query_type="DOCUMENT_RETRIEVAL", answer="The total is 360.", used_model_tier="fast_llm",
        verifier_metadata={"verification_status": "passed", "signals": {"math_match": True, "evidence_overlap_ratio": 0.9}},
        calculator_succeeded=math, rag_succeeded=rag, calculation_required=True,
        retrieval_required=True, verification_required=True,
    )
    assert (assessment.verification_status == "passed") is expected


def test_valid_evidence_reuse_points_to_original_call(manager, monkeypatch):
    provider = manager.registry.get("fast_llm").provider

    def respond(prompt, *, model_name, **kwargs):
        answer = "The result is 350." if model_name == manager.config.gemini_fast_model else "The result is 360."
        return ProviderResponse(answer, provider.provider_name, model_name, 0)

    monkeypatch.setattr(provider, "generate", respond)
    result = manager.execute_query(query="What is 15% of 2400?", persist=False)
    steps = [row for row in result["executions"] if row["component_name"] == "calculator"]
    assert len(steps) == 1
    assert result["attempt_trace"][1]["reused_evidence"]["calculator"] == steps[0]["metadata"]["invocation_id"]
    assert result["verification"] == "passed" and "360" in result["answer"]


def test_unavailable_reasoning_verifier_does_not_approve_or_regenerate(manager, monkeypatch):
    monkeypatch.setattr(manager.registry.get("verifier"), "is_available", lambda: (False, "offline"))
    result = manager.execute_query(query="Verify whether all prime numbers are odd.", persist=False)
    assert result["status"] == "completed" and result["verification"] != "passed"
    assert result["escalation_count"] == 0
