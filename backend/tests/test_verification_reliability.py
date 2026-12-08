"""Phase 2 verification reliability regression tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from backend.components.calculator import CalculatorComponent, safe_eval_math
from backend.components.registry import ComponentRegistry
from backend.components.verifier import VerifierComponent
from backend.config import Config
from backend.core.confidence import ConfidenceEvaluator
from backend.core.execution_manager import ExecutionManager
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository
from backend.providers.base import ModelProvider, ProviderError, ProviderResponse, ProviderTimeoutError
from backend.providers.gemini_provider import GeminiProvider
from backend.services.cost_tracker import CostTracker


class _FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now


class _ScriptedProvider(ModelProvider):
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
        call = {
            "index": len(self.calls) + 1,
            "model_name": model_name,
            "prompt": prompt,
            "system_instruction": system_instruction,
            "timeout_seconds": timeout_seconds,
        }
        self.calls.append(call)
        return self.handler(call, self.cost_tracker)


def _ok(tracker: CostTracker, model: str, text: str, in_tok: int = 40, out_tok: int = 15) -> ProviderResponse:
    cost, status = tracker.calculate_cost(model, in_tok, out_tok)
    return ProviderResponse(
        text=text,
        provider="gemini",
        model_name=model,
        latency_ms=50.0,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=in_tok + out_tok,
        estimated_cost=cost,
        cost_status=status,
    )


def _make_manager(tmp_path, handler, **cfg_overrides):
    db_file = tmp_path / "phase2.db"
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    policy_path = Path(__file__).resolve().parent.parent / "routing_policy.yaml"
    defaults = dict(
        database_url=f"sqlite:///{db_file}",
        gemini_api_key="test-key",
        gemini_fast_model="gemini-3.5-flash-lite",
        gemini_advanced_model="gemini-4-hydrogen",
        pricing_config_path=pricing_path,
        routing_policy_path=policy_path,
        max_execution_time_seconds=30,
        max_retries=0,
        max_escalations=2,
    )
    defaults.update(cfg_overrides)
    cfg = Config(**defaults)
    db = DatabaseManager(cfg.sqlite_path)
    db.initialize()
    repo = RequestRepository(db)
    tracker = CostTracker(pricing_path)
    provider = _ScriptedProvider(tracker, handler)
    registry = ComponentRegistry.from_config(cfg, provider)
    registry.get("rag_pipeline").prefer_sentence_transformers = False
    manager = ExecutionManager(config=cfg, registry=registry, repository=repo, clock=_FakeClock())
    return manager, repo, registry, provider


def test_numeric_substring_false_positives_rejected():
    v = VerifierComponent()
    meta = {"kind": "percentage", "numeric_result": 360.0}

    ok = v.execute({"query": "What is 15% of 2400?", "candidate_answer": "15% of 2400 is 360.", "calculator_metadata": meta})
    assert ok.metadata["verification_status"] == "passed"

    for bad_answer in ("3600", "The result is 1360.", "The value is 12.360."):
        res = v.execute({"query": "What is 15% of 2400?", "candidate_answer": bad_answer, "calculator_metadata": meta})
        assert res.metadata["verification_status"] == "failed", bad_answer
        assert res.metadata["signals"]["math_match"] is False


def test_incorrect_integer_rounding_rejected():
    v = VerifierComponent()
    meta = {"kind": "arithmetic", "numeric_result": 12.49, "precision": 2}
    res = v.execute({"query": "What is 24.98 / 2?", "candidate_answer": "The answer is 12.", "calculator_metadata": meta})
    assert res.metadata["verification_status"] == "failed"
    assert res.metadata["signals"]["math_match"] is False


def test_negative_and_decimal_numbers_validated():
    v = VerifierComponent()
    neg_meta = {"kind": "arithmetic", "numeric_result": -42.5, "precision": 6}
    assert (
        v.execute({"query": "What is 10 - 52.5?", "candidate_answer": "The result is -42.5.", "calculator_metadata": neg_meta})
        .metadata["verification_status"]
        == "passed"
    )
    assert (
        v.execute({"query": "What is 10 - 52.5?", "candidate_answer": "The result is 42.5.", "calculator_metadata": neg_meta})
        .metadata["verification_status"]
        == "failed"
    )


def test_thousands_separators_and_scientific_notation():
    # Multi-group thousands separators and Unicode operators in calculator
    assert safe_eval_math("1,000,000 \u00f7 2 \u00d7 3") == 1500000.0

    v = VerifierComponent()
    big_meta = {"kind": "arithmetic", "numeric_result": 1500000.0, "precision": 6}
    assert (
        v.execute({"query": "Compute 1,000,000 / 2 * 3", "candidate_answer": "The answer is 1,500,000.", "calculator_metadata": big_meta})
        .metadata["verification_status"]
        == "passed"
    )
    assert (
        v.execute({"query": "Compute 1,000,000 / 2 * 3", "candidate_answer": "The answer is 1.5e6.", "calculator_metadata": big_meta})
        .metadata["verification_status"]
        == "passed"
    )

    sci_meta = {"kind": "arithmetic", "numeric_result": -0.00023, "precision": 6}
    assert (
        v.execute({"query": "Compute -2.3e-4", "candidate_answer": "The value is -2.3E-4.", "calculator_metadata": sci_meta})
        .metadata["verification_status"]
        == "passed"
    )
    assert (
        v.execute({"query": "Compute -2.3e-4", "candidate_answer": "The value is 0.0.", "calculator_metadata": sci_meta})
        .metadata["verification_status"]
        == "failed"
    )


def test_negated_and_contradictory_numerical_conclusions_rejected():
    v = VerifierComponent()
    meta = {"kind": "percentage", "numeric_result": 360.0}

    negated = v.execute(
        {"query": "What is 15% of 2400?", "candidate_answer": "The answer is not 360.", "calculator_metadata": meta}
    )
    assert negated.metadata["verification_status"] == "failed"
    assert negated.metadata["signals"]["math_match"] is False

    contradictory = v.execute(
        {
            "query": "What is 15% of 2400?",
            "candidate_answer": "The answer is 360. Wait, the final answer is 420.",
            "calculator_metadata": meta,
        }
    )
    assert contradictory.metadata["verification_status"] == "failed"
    assert contradictory.metadata["signals"]["math_match"] is False


def test_interest_versus_total_amount_validation():
    calc = CalculatorComponent()
    v = VerifierComponent()

    total_query = "What is the total amount on 50,000 at 8% compound interest for 3 years?"
    calc_res = calc.execute({"query": total_query})
    assert calc_res.status == "completed"
    assert calc_res.metadata["requested_fields"] == ["total_amount"]
    assert calc_res.metadata["numeric_result"] == 62985.60

    # Answer containing ONLY interest must fail when total amount was requested
    only_interest = v.execute(
        {
            "query": total_query,
            "candidate_answer": "The compound interest earned is 12,985.60.",
            "calculator_metadata": calc_res.metadata,
        }
    )
    assert only_interest.metadata["verification_status"] == "failed"

    # Answer containing total amount passes
    with_total = v.execute(
        {
            "query": total_query,
            "candidate_answer": "The total amount after 3 years is ₹62,985.60.",
            "calculator_metadata": calc_res.metadata,
        }
    )
    assert with_total.metadata["verification_status"] == "passed"


def test_requests_requiring_both_financial_results():
    calc = CalculatorComponent()
    v = VerifierComponent()

    both_query = "Calculate both the compound interest and total amount on 50,000 at 8% for 3 years."
    calc_res = calc.execute({"query": both_query})
    assert calc_res.status == "completed"
    assert calc_res.metadata["requested_fields"] == ["interest", "total_amount"]
    assert calc_res.metadata["requested_results"] == {"interest": 12985.60, "total_amount": 62985.60}

    # Missing one of the two fails
    partial_ans = v.execute(
        {
            "query": both_query,
            "candidate_answer": "The compound interest is 12,985.60.",
            "calculator_metadata": calc_res.metadata,
        }
    )
    assert partial_ans.metadata["verification_status"] == "failed"

    # Correctly labeled both passes
    both_ans = v.execute(
        {
            "query": both_query,
            "candidate_answer": "Compound Interest = 12,985.60 and Total Amount = 62,985.60.",
            "calculator_metadata": calc_res.metadata,
        }
    )
    assert both_ans.metadata["verification_status"] == "passed"


def test_monthly_compounding_with_duration_in_months_and_non_finite_rejection():
    calc = CalculatorComponent()
    res = calc.execute({"query": "Calculate compound interest on 10,000 at 12% for 6 months compounded monthly."})
    assert res.status == "completed"
    assert res.metadata["compounding_per_year"] == 12
    assert abs(res.metadata["years"] - 0.5) < 1e-6
    assert abs(res.metadata["total_amount"] - 10615.20) < 0.01
    assert abs(res.metadata["interest"] - 615.20) < 0.01

    # Non-finite results must be rejected
    bad = calc.execute({"query": "Calculate 1e308 * 10"})
    assert bad.status == "failed"
    assert bad.error_code in {"calculation_error", "parse_error"}


def test_valid_concise_answers_and_elaboration_completeness():
    v = VerifierComponent()
    for q, ans in (
        ("What is the capital of France?", "Paris."),
        ("Who manages Project Orion?", "Sarah Mitchell."),
        ("Is Python case-sensitive?", "Yes."),
    ):
        res = v.execute({"query": q, "candidate_answer": ans})
        assert res.metadata["verification_status"] == "passed", (q, ans)

    # Short answer to an elaboration/comparison prompt should still fail completeness
    brief_complex = v.execute(
        {
            "query": "Compare microservices and modular monoliths and explain the trade-offs.",
            "candidate_answer": "Modular monoliths.",
        }
    )
    assert brief_complex.metadata["verification_status"] == "failed"


def test_empty_answer_fails():
    v = VerifierComponent()
    res = v.execute({"query": "What is the capital of France?", "candidate_answer": "   \n  "})
    assert res.metadata["verification_status"] == "failed"
    assert res.metadata["signals"]["non_empty"] is False


def test_strict_pass_and_fail_parsing():
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    tracker = CostTracker(pricing_path)

    for text, expected_status, expected_passed in (
        ("  pass  \nLooks complete.", "passed", True),
        ("FAIL\nMisses comparison criteria.", "failed", False),
    ):
        provider = _ScriptedProvider(tracker, lambda c, t, txt=text: _ok(t, c["model_name"], txt))
        v = VerifierComponent(provider=provider, verifier_model="gemini-3.5-flash-lite")
        res = v.execute({"query": "Explain supervised learning.", "candidate_answer": "Supervised learning uses labeled training data.", "use_llm_verifier": True})
        assert res.metadata["verification_status"] == expected_status
        assert res.metadata["signals"]["llm_verifier_passed"] is expected_passed


def test_malformed_verifier_verdicts_partial_and_preserve_tokens_and_cost():
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    tracker = CostTracker(pricing_path)

    for malformed_text in ("NOT PASS: uncertain", "BYPASS\nSkipping", "CANNOT PASS this check"):
        provider = _ScriptedProvider(tracker, lambda c, t, txt=malformed_text: _ok(t, c["model_name"], txt, in_tok=55, out_tok=12))
        v = VerifierComponent(provider=provider, verifier_model="gemini-3.5-flash-lite")
        res = v.execute(
            {
                "query": "Verify this claim.",
                "candidate_answer": "The Earth revolves around the Sun in an elliptical orbit.",
                "use_llm_verifier": True,
            }
        )
        assert res.metadata["verification_status"] == "partial", malformed_text
        assert res.metadata["signals"]["llm_verifier_verdict"] == "MALFORMED"
        assert res.metadata["signals"]["llm_verifier_malformed"] is True
        assert res.metadata["signals"]["llm_verifier_notes"] == malformed_text
        assert res.input_tokens == 55
        assert res.output_tokens == 12
        assert res.estimated_cost is not None and res.estimated_cost > 0


def test_uncertain_verdict_handling():
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    tracker = CostTracker(pricing_path)
    provider = _ScriptedProvider(
        tracker,
        lambda c, t: _ok(t, c["model_name"], "UNCERTAIN\nExternal factual claim cannot be verified.", in_tok=60, out_tok=18),
    )
    v = VerifierComponent(provider=provider, verifier_model="gemini-3.5-flash-lite")
    res = v.execute(
        {
            "query": "Verify whether this claim is accurate.",
            "candidate_answer": "This statement appears plausible based on standard physics.",
            "use_llm_verifier": True,
        }
    )
    assert res.metadata["verification_status"] == "partial"
    assert res.metadata["signals"]["llm_verifier_verdict"] == "UNCERTAIN"
    assert res.metadata["signals"]["llm_verifier_inconclusive"] is True
    assert res.input_tokens == 60
    assert res.output_tokens == 18
    assert res.estimated_cost is not None and res.estimated_cost > 0


def test_verifier_provider_timeout_results_in_partial_verification():
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    tracker = CostTracker(pricing_path)

    def timeout_handler(_call, _tracker):
        raise ProviderTimeoutError("Verifier timed out")

    provider = _ScriptedProvider(tracker, timeout_handler)
    v = VerifierComponent(provider=provider, verifier_model="gemini-3.5-flash-lite")
    res = v.execute(
        {
            "query": "Compare microservices vs monoliths.",
            "candidate_answer": "Microservices scale independently while modular monoliths simplify deployment and reduce latency.",
            "use_llm_verifier": True,
        }
    )
    assert res.metadata["verification_status"] == "partial"
    assert res.metadata["signals"]["llm_verifier_error_code"] == "timeout"


def test_calculator_success_does_not_override_explicit_verification_failure():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)
    # Explicit failed verification must stay failed even if calculator_succeeded=True and used_model_tier=None
    failed = ev.evaluate(
        query_type="CALCULATION",
        answer="Some unrelated text without confirmed value.",
        verifier_metadata={"verification_status": "failed", "issues": ["Missing numeric result"], "signals": {}},
        used_model_tier=None,
        calculator_succeeded=True,
        calculator_answer_confirmed=False,
    )
    assert failed.verification_status == "failed"
    assert failed.should_escalate is True

    partial = ev.evaluate(
        query_type="CALCULATION",
        answer="Ambiguous calculation text.",
        verifier_metadata={"verification_status": "partial", "issues": [], "signals": {}},
        used_model_tier=None,
        calculator_succeeded=True,
        calculator_answer_confirmed=False,
    )
    assert partial.verification_status == "partial"


def test_mandatory_incomplete_verification_triggers_escalation(tmp_path):
    def handler(call, tracker):
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            if model == "gemini-3.5-flash-lite" and len( [c for c in provider.calls if c["model_name"] == "gemini-4-hydrogen"] ) == 0:
                return _ok(tracker, model, "UNCERTAIN\nNeed deeper verification.")
            return _ok(tracker, model, "PASS\nVerified thoroughly.")
        if model == "gemini-3.5-flash-lite":
            return _ok(tracker, model, "Initial answer needing verification.")
        return _ok(tracker, model, "Detailed verified answer from advanced model.")

    manager, _repo, _reg, provider = _make_manager(tmp_path, handler, max_escalations=2)
    res = manager.execute_query(query="Verify whether this statement is accurate: water boils at 100C at sea level.")
    assert res["status"] == "completed"
    assert res["escalation_count"] == 1
    assert res["escalation_history"][0]["decision_type"] == "escalation"
    assert res["verification"] == "passed"


def test_operational_fallback_does_not_contaminate_answer_prompt(tmp_path):
    def handler(call, tracker):
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            return _ok(tracker, model, "PASS\nClean university architecture answer.")
        if model == "gemini-4-hydrogen":
            raise ProviderError("503 UNAVAILABLE", error_code="server_error", retryable=True)
        return _ok(tracker, model, "A university support system should separate private data from routing.")

    manager, _repo, _reg, provider = _make_manager(tmp_path, handler)
    res = manager.execute_query(
        query="Compare the limitations of centralized vs federated university support architectures and recommend one."
    )
    assert res["status"] == "completed"
    assert res["escalation_history"][0]["decision_type"] == "fallback"

    fallback_prompt = provider.calls[1]["prompt"]
    assert "Operational provider failure" not in fallback_prompt
    assert "falling back to fast_llm" not in fallback_prompt
    assert "503 UNAVAILABLE" not in fallback_prompt

    # Verify explicit user queries about operational timeouts/fallbacks are preserved untouched
    provider.calls.clear()
    res_explicit = manager.execute_query(
        query="Explain how an AI router should handle provider timeouts and model fallback."
    )
    assert res_explicit["status"] == "completed"
    assert "provider timeouts and model fallback" in provider.calls[0]["prompt"]


def test_calculator_only_execution_without_provider_credentials(tmp_path):
    db_file = tmp_path / "calc_only.db"
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    cfg = Config(database_url=f"sqlite:///{db_file}", gemini_api_key="", pricing_config_path=pricing_path)
    db = DatabaseManager(cfg.sqlite_path)
    db.initialize()
    repo = RequestRepository(db)
    tracker = CostTracker(pricing_path)
    provider = GeminiProvider(api_key="", cost_tracker=tracker)
    registry = ComponentRegistry.from_config(cfg, provider)
    manager = ExecutionManager(config=cfg, registry=registry, repository=repo)

    res = manager.execute_query(query="Calculate compound interest on 10,000 at 12% for 6 months compounded monthly.")
    assert res["status"] == "completed"
    assert res["verification"] == "passed"
    assert res["estimated_cost"] == 0.0
    assert res["route"] == ["calculator", "verifier"]
    assert "10,615.20" in res["answer"] or "615.20" in res["answer"]


# Regression tests for financial intent and formatted calculations.

_FINANCIAL_REGRESSION_QUERY = (
    "Calculate the compound interest and total final amount "
    "on a principal of 100,000 at an annual interest rate "
    "of 12%, compounded monthly for 6 months. "
    "Show the formula and calculation, and round both "
    "results to two decimal places."
)


def _verify_financial_regression(answer):
    calc = CalculatorComponent().execute({
        "query": _FINANCIAL_REGRESSION_QUERY
    })

    return VerifierComponent().execute({
        "query": _FINANCIAL_REGRESSION_QUERY,
        "candidate_answer": answer,
        "calculator_metadata": calc.metadata,
        "use_llm_verifier": False,
    })


def test_financial_total_final_amount_intent():
    result = CalculatorComponent().execute({
        "query": _FINANCIAL_REGRESSION_QUERY
    })

    assert result.status == "completed"
    assert result.metadata["requested_fields"] == [
        "interest", "total_amount"
    ]
    assert result.metadata["requested_results"] == {
        "interest": 6152.02,
        "total_amount": 106152.02,
    }


def test_financial_input_parameters_not_conclusions():
    result = _verify_financial_regression("""
Principal amount = 100,000
Annual interest rate = 12%
Total compounding periods = 6

Compound Interest = 6,152.02
Total Final Amount = 106,152.02
""")

    assert result.metadata["verification_status"] == "passed"
    assert result.metadata["signals"]["math_match"] is True


def test_financial_intermediate_equations_not_conclusions():
    result = _verify_financial_regression("""
Principal amount = 100,000
Annual interest rate = 12%
Total compounding periods = 6

A = 100,000 * (1 + 0.12/12)^6
A = 100,000 * (1.01)^6
A = 100,000 * 1.061520150601 = 106,152.02

CI = 106,152.02 - 100,000.00 = 6,152.02

### Final Results
- **Compound Interest:** 6,152.02
- **Total Final Amount:** 106,152.02
""")

    assert result.metadata["verification_status"] == "passed"


def test_financial_markdown_latex_answer():
    result = _verify_financial_regression(r"""
Principal amount = ₹100,000
Annual interest rate = 12%
Total compounding periods = 6

$$A = 100,000 \times (1.01)^6$$
$$A = 100,000 \times 1.061520150601 = 106,152.02$$
$$CI = 106,152.02 - 100,000.00 = 6,152.02$$

### Final Results
- **Compound Interest:** ₹6,152.02
- **Total Final Amount:** ₹106,152.02
""")

    assert result.metadata["verification_status"] == "passed"


def test_financial_missing_required_result_rejected():
    result = _verify_financial_regression(
        "Compound Interest = 6,152.02"
    )

    assert result.metadata["verification_status"] == "failed"


def test_financial_wrong_final_result_rejected():
    result = _verify_financial_regression("""
Principal amount = 100,000
Compound Interest = 6,152.02
Total Final Amount = 105,830.05
""")

    assert result.metadata["verification_status"] == "failed"


def test_financial_contradictory_results_rejected():
    result = _verify_financial_regression("""
Compound Interest = 6,152.02
Total Final Amount = 106,152.02
Total Final Amount = 105,830.05
""")

    assert result.metadata["verification_status"] == "failed"


def test_financial_annual_rate_percent_and_decimal():
    result = _verify_financial_regression(r"""
Annual interest rate (in decimal) = $12\% = 0.12$
Compound Interest = ₹6,152.02
Total Final Amount = ₹106,152.02
""")
    assert result.metadata["verification_status"] == "passed"
    assert result.metadata["signals"]["math_match"] is True


def test_financial_latex_monthly_rate_calculation():
    result = _verify_financial_regression(r"""
$$\frac{r}{n} = \frac{0.12}{12} = 0.01$$
The monthly interest rate is 0.01.
Compound Interest = ₹6,152.02
Total Final Amount = ₹106,152.02
""")
    assert result.metadata["verification_status"] == "passed"


def test_financial_compounding_period_calculation():
    result = _verify_financial_regression(r"""
$$nt = 12 \times 0.5 = 6$$
Compound Interest = ₹6,152.02
Total Final Amount = ₹106,152.02
""")
    assert result.metadata["verification_status"] == "passed"


def test_financial_exponents_and_unevaluated_expressions():
    # Valid final results alongside unevaluated exponential expressions pass
    ok = _verify_financial_regression(r"""
$$A = 100,000 \times \left(1 + \frac{0.12}{12}\right)^{12 \times 0.5}$$
$$A = 100,000 \times (1.01)^6$$
Compound Interest = ₹6,152.02
Total Final Amount = ₹106,152.02
""")
    assert ok.metadata["verification_status"] == "passed"

    # Expression-only without evaluated final results must fail
    expr_only = _verify_financial_regression(r"$$A = 100,000 \times (1.01)^6$$")
    assert expr_only.metadata["verification_status"] == "failed"


def test_financial_symbolic_a_and_ci_approximations():
    result = _verify_financial_regression(r"""
$$A \approx 106,152.02$$
$$\text{CI} \approx 6,152.02$$
""")
    assert result.metadata["verification_status"] == "passed"
    assert result.metadata["signals"]["math_match"] is True


def test_financial_full_multistep_markdown_latex_response():
    result = _verify_financial_regression(r"""
### Compound Interest Calculation

1. **Given Parameters:**
   - Principal ($P$) = ₹100,000
   - Annual interest rate (in decimal) = $12\% = 0.12$
   - Compounding frequency = monthly ($n = 12$)
   - Duration ($t$) = 6 months ($0.5$ years)

2. **Intermediate Calculations:**
   $$\frac{r}{n} = \frac{0.12}{12} = 0.01$$
   $$nt = 12 \times 0.5 = 6$$
   $$A = 100,000 \times (1.01)^6$$
   $$A = 100,000 \times 1.061520150601 = 106,152.02$$

3. **Final Values:**
   $$A \approx 106,152.02$$
   $$\text{CI} \approx 6,152.02$$

- **Compound Interest:** ₹6,152.02
- **Total Final Amount:** ₹106,152.02
""")
    assert result.metadata["verification_status"] == "passed"
    assert result.metadata["signals"]["math_match"] is True


def test_financial_correct_summary_with_unrelated_intermediate_values():
    result = _verify_financial_regression(r"""
Step 1: Annual rate = 12% = 0.12.
Step 2: Monthly rate = 0.01.
Step 3: Total compounding periods = 6.
Step 4: Growth factor = 1.06152015.
Therefore, the Compound Interest is ₹6,152.02 and the Total Final Amount is ₹106,152.02.
""")
    assert result.metadata["verification_status"] == "passed"


def test_financial_incorrect_symbolic_result_with_correct_textual_summary_rejected():
    result = _verify_financial_regression(r"""
$$A \approx 105,000.00$$
$$\text{CI} \approx 6,152.02$$

### Final Summary
- **Compound Interest:** ₹6,152.02
- **Total Final Amount:** ₹106,152.02
""")
    assert result.metadata["verification_status"] == "failed"


def test_financial_missing_result_appearing_only_in_intermediate_expression_rejected():
    # 106,152.02 appears only as a subtraction operand, NOT as an evaluated total_amount result
    result = _verify_financial_regression(r"""
$$CI = 106,152.02 - 100,000.00 = 6,152.02$$
Compound Interest = ₹6,152.02
""")
    assert result.metadata["verification_status"] == "failed"


def test_financial_swapped_labels_rejected():
    result = _verify_financial_regression(r"""
$$\text{CI} \approx 106,152.02$$
$$A \approx 6,152.02$$
""")
    assert result.metadata["verification_status"] == "failed"


def test_financial_incorrect_one_cent_rejected_and_higher_precision_accepted():
    one_cent_low = _verify_financial_regression(
        "Compound Interest = ₹6,152.01\nTotal Final Amount = ₹106,152.02"
    )
    assert one_cent_low.metadata["verification_status"] == "failed"

    one_cent_high = _verify_financial_regression(
        "Compound Interest = ₹6,152.02\nTotal Final Amount = ₹106,152.03"
    )
    assert one_cent_high.metadata["verification_status"] == "failed"

    higher_precision = _verify_financial_regression(
        "Compound Interest = ₹6,152.0151\nTotal Final Amount = ₹106,152.0151"
    )
    assert higher_precision.metadata["verification_status"] == "passed"


def test_single_result_financial_queries_with_intermediate_calculations():
    calc = CalculatorComponent()
    v = VerifierComponent()

    total_only_q = (
        "What is the total final amount on a principal of 100,000 at 12% compound interest, "
        "compounded monthly for 6 months?"
    )
    total_meta = calc.execute({"query": total_only_q}).metadata
    res_total = v.execute(
        {
            "query": total_only_q,
            "candidate_answer": r"""
Annual interest rate = $12\% = 0.12$
$$\frac{r}{n} = \frac{0.12}{12} = 0.01$$
$$nt = 12 \times 0.5 = 6$$
$$A = 100,000 \times (1.01)^6 \approx ₹106,152.02$$
""",
            "calculator_metadata": total_meta,
        }
    )
    assert res_total.metadata["verification_status"] == "passed"

    interest_only_q = (
        "Calculate the compound interest on 100,000 at 12%, compounded monthly for 6 months."
    )
    int_meta = calc.execute({"query": interest_only_q}).metadata
    res_int = v.execute(
        {
            "query": interest_only_q,
            "candidate_answer": r"""
$$\frac{r}{n} = \frac{0.12}{12} = 0.01$$
$$nt = 6$$
$$\text{CI} \approx ₹6,152.02$$
""",
            "calculator_metadata": int_meta,
        }
    )
    assert res_int.metadata["verification_status"] == "passed"


def test_inline_multiple_financial_result_labels():
    for inline_ans in (
        "The compound interest is ₹6,152.02 and the total final amount is ₹106,152.02.",
        "CI = $6,152.02 | A = $106,152.02",
        "| Compound Interest | ₹6,152.02 |\n| Total Final Amount | ₹106,152.02 |",
    ):
        res = _verify_financial_regression(inline_ans)
        assert res.metadata["verification_status"] == "passed", inline_ans


def test_ambiguous_numerical_roles_return_partial_while_contradictions_fail():
    # Arbitrary unknown variables X, Y should not be treated as established financial labels -> partial
    ambig_vars = _verify_financial_regression("X = 6,152.02; Y = 106,152.02")
    assert ambig_vars.metadata["verification_status"] == "partial"

    # Unlabeled prose numbers with no conclusion cue -> partial
    ambig_prose = _verify_financial_regression(
        "Some figures mentioned in notes include 5,000.00, 6,152.02, 106,152.02, and 12,000.00."
    )
    assert ambig_prose.metadata["verification_status"] == "partial"

    # Genuine contradiction must still fail (never downgraded to partial)
    genuine_contradiction = _verify_financial_regression(
        "X = 6,152.02; Total Final Amount = 106,152.02; Total Final Amount = 105,000.00"
    )
    assert genuine_contradiction.metadata["verification_status"] == "failed"

def test_interest_only_companion_total_validation():
    from backend.components.calculator import CalculatorComponent
    from backend.components.verifier import VerifierComponent

    query = (
        "Calculate only the compound interest on a principal "
        "of 100,000 at an annual interest rate of 12%, "
        "compounded monthly for 6 months."
    )

    calc = CalculatorComponent().execute({"query": query})

    assert calc.metadata["requested_fields"] == ["interest"]

    cases = [
        ("Compound Interest: 6,152.02", "passed"),
        (
            "Compound Interest: 6,152.02\n"
            "Total Amount: 106,152.02",
            "passed",
        ),
        (
            "Compound Interest: 6,152.02\n"
            "Total Amount: 105,000.00",
            "failed",
        ),
        ("Compound Interest: 5,000.00", "failed"),
    ]

    for answer, expected_status in cases:
        result = VerifierComponent().execute({
            "query": query,
            "candidate_answer": answer,
            "calculator_metadata": calc.metadata,
            "use_llm_verifier": False,
        })

        assert (
            result.metadata["verification_status"]
            == expected_status
        ), result.metadata


def test_total_only_companion_interest_validation():
    from backend.components.calculator import CalculatorComponent
    from backend.components.verifier import VerifierComponent

    query = (
        "Calculate the total final amount on a principal "
        "of 100,000 at an annual interest rate of 12%, "
        "compounded monthly for 6 months."
    )

    calc = CalculatorComponent().execute({"query": query})

    assert calc.metadata["requested_fields"] == ["total_amount"]

    cases = [
        ("Total Amount: 106,152.02", "passed"),
        (
            "Total Amount: 106,152.02\n"
            "Compound Interest: 6,152.02",
            "passed",
        ),
        (
            "Total Amount: 106,152.02\n"
            "Compound Interest: 5,000.00",
            "failed",
        ),
        ("Total Amount: 105,000.00", "failed"),
    ]

    for answer, expected_status in cases:
        result = VerifierComponent().execute({
            "query": query,
            "candidate_answer": answer,
            "calculator_metadata": calc.metadata,
            "use_llm_verifier": False,
        })

        assert (
            result.metadata["verification_status"]
            == expected_status
        ), result.metadata
        
def test_nested_diagnostic_formula_verification():
    from backend.components.verifier import _validate_numeric_answer

    examples = [
        "Result: 360 (Formula: (15 / 100) * 2400)",
        "Result: 360 (Formula: ((15 / 100) * 2400))",
        "Result: 360 (Formula: (((15 / 100) * 2400)))",
    ]

    for answer in examples:
        match, ambiguous, issues, signals = _validate_numeric_answer(
            query="What is 15% of 2400?",
            answer=answer,
            calc_meta={
                "kind": "arithmetic",
                "numeric_result": 360.0,
            },
        )

        assert match is True
        assert ambiguous is False
        assert not issues


def test_multiple_balanced_diagnostic_blocks():
    from backend.components.verifier import (
        _strip_diagnostic_parentheticals,
    )

    answer = (
        "Result: 360 "
        "(Formula: (15 / 100) * 2400) "
        "(Expression: ((0.15) * 2400)) "
        "(Principal=2400, Rate=15)"
    )

    cleaned = _strip_diagnostic_parentheticals(answer)

    assert cleaned.strip() == "Result: 360"


def test_nested_formula_does_not_hide_contradictory_result():
    from backend.components.verifier import _validate_numeric_answer

    answer = (
        "Result: 360 "
        "(Formula: (15 / 100) * 2400). "
        "Final result: 999."
    )

    match, ambiguous, issues, signals = _validate_numeric_answer(
        query="What is 15% of 2400?",
        answer=answer,
        calc_meta={
            "kind": "arithmetic",
            "numeric_result": 360.0,
        },
    )

    assert match is False
    assert ambiguous is False
    assert issues


def test_unclosed_diagnostic_parentheses_preserved():
    from backend.components.verifier import (
        _strip_diagnostic_parentheticals,
    )

    answer = "Result: 360 (Formula: (15 / 100) * 2400"

    assert _strip_diagnostic_parentheticals(answer) == answer