"""Phase 3B.2 tests: intelligent escalation, target validation, budget reserves, E87 metadata, and structured feedback."""

from __future__ import annotations

import json
import math
from pathlib import Path

from backend.components.base import ComponentCapabilities, ComponentResult, ComputationalComponent
from backend.components.llm_base import BaseLLMComponent
from backend.components.registry import ComponentRegistry
from backend.config import Config
from backend.core.budget_manager import BudgetPolicyConfig, ExecutionBudget
from backend.core.confidence import ConfidenceAssessment
from backend.core.correction import (
    MAX_PREVIOUS_ANSWER_CHARS,
    MAX_TOTAL_CORRECTION_CHARS,
    MAX_VERIFICATION_ISSUE_CHARS,
    MAX_VERIFICATION_ISSUES,
    MAX_VERIFIER_NOTES_CHARS,
    build_correction_context,
)
from backend.core.escalation import EscalationManager, OperationalFailureInfo
from backend.core.execution_manager import ExecutionManager
from backend.core.router import DynamicRouter, RoutingDecision
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository
from backend.providers.base import ModelProvider, ProviderError, ProviderResponse
from backend.services.cost_tracker import CostTracker


class _FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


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


def _ok(tracker: CostTracker, model: str, text: str, in_tok: int = 35, out_tok: int = 15) -> ProviderResponse:
    cost, status = tracker.calculate_cost(model, in_tok, out_tok)
    return ProviderResponse(
        text=text,
        provider="gemini",
        model_name=model,
        latency_ms=30.0,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=in_tok + out_tok,
        estimated_cost=cost,
        cost_status=status,
    )


def _make_env(tmp_path, handler, **cfg_overrides):
    db_file = tmp_path / "phase3b2.db"
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    policy_path = Path(__file__).resolve().parent.parent / "routing_policy.yaml"
    clock = _FakeClock(0.0)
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
    manager = ExecutionManager(config=cfg, registry=registry, repository=repo, clock=clock)
    return manager, repo, registry, provider, clock


def _routing(
    *,
    query_type: str = "COMPLEX_REASONING",
    pipeline: list[str] | None = None,
    escalation_pipeline: list[str] | None = None,
    fallback_pipeline: list[str] | None = None,
    max_escalations: int = 2,
    verification_required: bool = True,
    use_llm_verifier: bool = True,
    unavailable: dict[str, str] | None = None,
) -> RoutingDecision:
    return RoutingDecision(
        query_type=query_type,
        pipeline=pipeline or ["fast_llm", "verifier"],
        escalation_pipeline=escalation_pipeline if escalation_pipeline is not None else ["advanced_llm", "verifier"],
        fallback_pipeline=fallback_pipeline if fallback_pipeline is not None else ["advanced_llm", "verifier"],
        max_escalations=max_escalations,
        verification_required=verification_required,
        use_llm_verifier=use_llm_verifier,
        explanation="Test routing.",
        unavailable_components=unavailable or {},
    )


def test_e30_e32_e94_structured_escalation_eligibility_cases():
    mgr = EscalationManager()
    budget = ExecutionBudget(max_escalations=2, max_execution_time_seconds=30.0)
    routing_fast = _routing(query_type="COMPLEX_REASONING", pipeline=["fast_llm", "verifier"])
    routing_adv = _routing(
        query_type="COMPLEX_REASONING",
        pipeline=["advanced_llm", "verifier"],
        escalation_pipeline=["advanced_llm", "verifier"],
        fallback_pipeline=["fast_llm", "verifier"],
    )

    # A: Passed verification without defects stops immediately
    passed_ok = ConfidenceAssessment(
        confidence_score=0.82,
        confidence_method="heuristic",
        verification_status="passed",
        should_escalate=False,
        explanation="Verified.",
        has_answer_quality_defect=False,
        verification_unavailable=False,
        assessment_reason_codes=["successful_heuristic_verification"],
    )
    dec_a = mgr.decide(assessment=passed_ok, routing=routing_fast, current_pipeline=routing_fast.pipeline, budget=budget)
    assert dec_a.should_escalate is False
    assert dec_a.decision_reason_code == "successful_completion"

    # B: Demonstrated answer-quality defect escalates
    defect = ConfidenceAssessment(
        confidence_score=0.35,
        confidence_method="heuristic",
        verification_status="failed",
        should_escalate=True,
        explanation="Defect.",
        has_answer_quality_defect=True,
        verification_unavailable=False,
        assessment_reason_codes=["demonstrated_incorrectness"],
    )
    dec_b = mgr.decide(assessment=defect, routing=routing_fast, current_pipeline=routing_fast.pipeline, budget=budget)
    assert dec_b.should_escalate is True
    assert dec_b.decision_type == "escalation"
    assert dec_b.decision_reason_code == "answer_quality_defect"

    # C: Operational verification failure without defect preserves usable candidate on BOTH fast & advanced
    ver_outage = ConfidenceAssessment(
        confidence_score=0.60,
        confidence_method="heuristic",
        verification_status="partial",
        should_escalate=True,  # even if ConfidenceEvaluator flagged threshold/mandatory incomplete
        explanation="Verifier timeout.",
        has_answer_quality_defect=False,
        verification_unavailable=True,
        assessment_reason_codes=["operational_verification_failure", "incomplete_verification"],
    )
    for rt in (routing_fast, routing_adv):
        dec_c = mgr.decide(assessment=ver_outage, routing=rt, current_pipeline=rt.pipeline, budget=budget)
        assert dec_c.should_escalate is False
        assert dec_c.decision_reason_code == "operational_verification_failure"
        assert dec_c.failure_category == "operational_verification_failure"

    # D: Simultaneous operational failure + genuine deterministic defect permits correction when check remains feasible
    both_calc = ConfidenceAssessment(
        confidence_score=0.30,
        confidence_method="heuristic_math_validation",
        verification_status="failed",
        should_escalate=True,
        explanation="Math wrong & LLM verifier timed out.",
        signals={"math_match": False, "llm_verifier_error": "timeout"},
        has_answer_quality_defect=True,
        verification_unavailable=True,
        assessment_reason_codes=["demonstrated_incorrectness", "operational_verification_failure"],
    )
    rt_calc = _routing(
        query_type="CALCULATION",
        pipeline=["calculator", "fast_llm", "verifier"],
        escalation_pipeline=["calculator", "advanced_llm", "verifier"],
        fallback_pipeline=["calculator", "advanced_llm", "verifier"],
        use_llm_verifier=False,
    )
    dec_d = mgr.decide(
        assessment=both_calc,
        routing=rt_calc,
        current_pipeline=rt_calc.pipeline,
        budget=budget,
        has_calculator_output=True,
    )
    assert dec_d.should_escalate is True
    assert dec_d.decision_reason_code == "answer_quality_defect"

    # E: Unrecoverable missing documents stops honestly; recoverable grounding gap with chunks can escalate
    missing_docs = ConfidenceAssessment(
        confidence_score=0.45,
        confidence_method="heuristic",
        verification_status="partial",
        should_escalate=True,
        explanation="Missing docs.",
        has_answer_quality_defect=False,
        verification_unavailable=False,
        confidence_limitations=["missing_retrieval_evidence"],
        assessment_reason_codes=["insufficient_supporting_evidence", "incomplete_verification"],
    )
    rt_rag = _routing(
        query_type="DOCUMENT_RETRIEVAL",
        pipeline=["rag_pipeline", "fast_llm", "verifier"],
        escalation_pipeline=["rag_pipeline", "advanced_llm", "verifier"],
        fallback_pipeline=["rag_pipeline", "advanced_llm", "verifier"],
        use_llm_verifier=False,
    )
    dec_e_unrec = mgr.decide(
        assessment=missing_docs,
        routing=rt_rag,
        current_pipeline=rt_rag.pipeline,
        budget=budget,
        has_retrieved_chunks=False,
    )
    assert dec_e_unrec.should_escalate is False
    assert dec_e_unrec.decision_reason_code == "insufficient_supporting_evidence"

    # F: Low heuristic confidence alone without defect on advanced_llm or SIMPLE stops cleanly
    low_conf_only = ConfidenceAssessment(
        confidence_score=0.55,
        confidence_method="heuristic_output_completeness",
        verification_status="passed",
        should_escalate=True,
        explanation="Low heuristic confidence.",
        has_answer_quality_defect=False,
        verification_unavailable=False,
    )
    dec_f_adv = mgr.decide(
        assessment=low_conf_only,
        routing=routing_adv,
        current_pipeline=routing_adv.pipeline,
        budget=budget,
    )
    assert dec_f_adv.should_escalate is False
    assert dec_f_adv.decision_reason_code == "low_heuristic_confidence"

    rt_simple = _routing(
        query_type="SIMPLE",
        pipeline=["fast_llm", "verifier"],
        escalation_pipeline=["advanced_llm", "verifier"],
        fallback_pipeline=["advanced_llm", "verifier"],
        verification_required=False,
        use_llm_verifier=False,
    )
    dec_f_simple = mgr.decide(
        assessment=low_conf_only,
        routing=rt_simple,
        current_pipeline=rt_simple.pipeline,
        budget=budget,
    )
    assert dec_f_simple.should_escalate is False
    assert dec_f_simple.decision_reason_code == "low_heuristic_confidence"


def test_e29_advanced_corrective_attempt_allowed_after_fast_to_advanced_escalation(tmp_path):
    # Query routed as VERIFICATION_REQUIRED (routing_policy.yaml max_escalations=2):
    # 1) fast_llm fails verifier -> escalates to advanced_llm (escalations_used=1)
    # 2) advanced_llm first draft fails verifier -> allows 1 corrective retry (escalations_used=2)
    # 3) advanced_llm revised draft passes -> completed without circular fast_llm fallback
    adv_calls = 0

    def handler(call, tracker):
        nonlocal adv_calls
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            if "Fully verified corrected explanation" in call["prompt"]:
                return _ok(tracker, model, "PASS: Corrected answer resolves all concerns.")
            if "Initial advanced draft" in call["prompt"]:
                return _ok(tracker, model, "FAIL: Omitted boiling-point pressure caveat.")
            return _ok(tracker, model, "FAIL: Fast draft missed atmospheric pressure condition.")
        if model == "gemini-3.5-flash-lite":
            return _ok(tracker, model, "Fast draft: water boils at 100C.")
        adv_calls += 1
        if adv_calls == 1:
            return _ok(tracker, model, "Initial advanced draft: water boils at 100C.")
        return _ok(tracker, model, "Fully verified corrected explanation: water boils at 100C at 1 atm pressure.")

    manager, _repo, _reg, _prov, _clock = _make_env(tmp_path, handler, max_escalations=2)
    res = manager.execute_query(query="Verify whether this statement is accurate: water boils at 100C.")
    assert res["status"] == "completed"
    assert res["verification"] == "passed"
    assert res["escalation_count"] == 2
    assert [e["decision_type"] for e in res["escalation_history"]] == [
        "escalation",
        "corrective_escalation",
    ]
    assert "Fully verified corrected explanation" in res["answer"]

    # Also verify corrective limit is enforced independently (max 1 corrective attempt)
    mgr = EscalationManager()
    budget = ExecutionBudget(max_escalations=3, escalations_used=2, max_execution_time_seconds=30.0)
    rt = _routing(
        query_type="VERIFICATION_REQUIRED",
        pipeline=["advanced_llm", "verifier"],
        escalation_pipeline=["advanced_llm", "verifier"],
        fallback_pipeline=["fast_llm", "verifier"],
        max_escalations=3,
    )
    defect = ConfidenceAssessment(
        confidence_score=0.35,
        confidence_method="heuristic",
        verification_status="failed",
        should_escalate=True,
        explanation="Failed.",
        has_answer_quality_defect=True,
    )
    stopped = mgr.decide(
        assessment=defect,
        routing=rt,
        current_pipeline=rt.pipeline,
        budget=budget,
        corrective_retries_used=1,
        max_corrective_retries=1,
    )
    assert stopped.should_escalate is False
    assert stopped.decision_reason_code == "corrective_limit_reached"


def test_e31_e46_e95_e96_target_validation_availability_and_same_model_guard(tmp_path):
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    policy_path = Path(__file__).resolve().parent.parent / "routing_policy.yaml"
    cfg_same = Config(
        database_url=f"sqlite:///{tmp_path / 'same.db'}",
        gemini_api_key="test-key",
        gemini_fast_model="gemini-3.5-flash-lite",
        gemini_advanced_model="gemini-3.5-flash-lite",  # identical model!
        pricing_config_path=pricing_path,
        routing_policy_path=policy_path,
    )
    tracker = CostTracker(pricing_path)
    provider = _ScriptedProvider(tracker, lambda c, t: _ok(t, c["model_name"], "OK"))
    reg_same = ComponentRegistry.from_config(cfg_same, provider)
    router = DynamicRouter(registry=reg_same, policy_path=policy_path)

    # Router must NOT configure quality escalation between identical underlying models
    from backend.core.classifier import ComplexityEstimator

    est = ComplexityEstimator()
    dec = router.route(est.estimate("What is 15% of 2400?"))
    assert dec.escalation_pipeline == []
    assert dec.fallback_pipeline == []

    # Even if routing metadata manually sets escalation_pipeline with same model, EscalationManager rejects both escalation & fallback
    mgr = EscalationManager()
    budget = ExecutionBudget(max_escalations=2, max_execution_time_seconds=30.0)
    fake_rt = _routing(
        query_type="CALCULATION",
        pipeline=["calculator", "fast_llm", "verifier"],
        escalation_pipeline=["calculator", "advanced_llm", "verifier"],
        fallback_pipeline=[],  # empty due to same-model config
        use_llm_verifier=False,
    )
    op_fail = OperationalFailureInfo("fast_llm", "server_error", "503", retryable=True)
    assess_fail = ConfidenceAssessment(0.0, "none", "failed", True, "Failed.", has_answer_quality_defect=True)
    fb_dec = mgr.decide(
        assessment=assess_fail,
        routing=fake_rt,
        current_pipeline=fake_rt.pipeline,
        budget=budget,
        attempt_failure=op_fail,
        registry=reg_same,
    )
    assert fb_dec.should_escalate is False
    assert fb_dec.decision_reason_code == "no_eligible_target"

    # Unavailable component in routing.unavailable_components or missing in live registry is rejected
    cfg_diff = Config(
        database_url=f"sqlite:///{tmp_path / 'diff.db'}",
        gemini_api_key="test-key",
        gemini_fast_model="gemini-3.5-flash-lite",
        gemini_advanced_model="gemini-4-hydrogen",
        pricing_config_path=pricing_path,
        routing_policy_path=policy_path,
    )
    reg_diff = ComponentRegistry.from_config(cfg_diff, provider)
    rt_unavail = _routing(
        query_type="COMPLEX_REASONING",
        pipeline=["fast_llm", "verifier"],
        escalation_pipeline=["advanced_llm", "verifier"],
        fallback_pipeline=["advanced_llm", "verifier"],
        unavailable={"advanced_llm": "Temporarily disabled"},
    )
    esc_unavail = mgr.decide(
        assessment=assess_fail,
        routing=rt_unavail,
        current_pipeline=rt_unavail.pipeline,
        budget=budget,
        registry=reg_diff,
    )
    assert esc_unavail.should_escalate is False
    assert esc_unavail.decision_reason_code == "no_eligible_target"

    # Candidate pipeline dropping required calculator step is rejected
    rt_drop_calc = _routing(
        query_type="CALCULATION",
        pipeline=["calculator", "fast_llm", "verifier"],
        escalation_pipeline=["advanced_llm", "verifier"],  # missing calculator!
        fallback_pipeline=["advanced_llm", "verifier"],
        use_llm_verifier=False,
    )
    esc_drop = mgr.decide(
        assessment=assess_fail,
        routing=rt_drop_calc,
        current_pipeline=rt_drop_calc.pipeline,
        budget=budget,
        registry=reg_diff,
    )
    assert esc_drop.should_escalate is False
    assert esc_drop.decision_reason_code == "no_eligible_target"


def test_e99_e100_budget_aware_corrective_eligibility_preserves_verification_reserve(tmp_path):
    clock_ref: list[_FakeClock] = []

    def handler(call, tracker):
        model = call["model_name"]
        if "strict factual and completeness verifier" in (call["system_instruction"] or ""):
            return _ok(tracker, model, "FAIL: Missed trade-off analysis.")
        # Consume 26.5s during Attempt 1 -> 3.5s left (< 5.0s complex verification reserve + 0.5s)
        clock_ref[0].advance(26.5)
        return _ok(tracker, model, "Usable draft with partial coverage.")

    manager, _repo, _reg, provider, clock = _make_env(tmp_path, handler, max_escalations=1)
    clock_ref.append(clock)

    res = manager.execute_query(
        query="Compare the limitations of microservices vs modular monoliths and recommend one."
    )
    assert res["status"] == "failed"
    # Should NOT authorize corrective regeneration when only 3.5s remains (< 5.0s ver reserve + 0.5s)
    assert res["escalation_count"] == 0
    assert "Usable draft" not in res["answer"]
    assert res["terminal_decision"]["previous_reason_code"] == "budget_exhausted"
    assert len(provider.calls) == 2  # 1 advanced_llm + 1 verifier only

    # Verify direct EscalationManager check returns budget_exhausted
    mgr = EscalationManager()
    c_clock = _FakeClock(0.0)
    budget = ExecutionBudget(max_execution_time_seconds=30.0, max_escalations=2, clock=c_clock)
    c_clock.advance(26.5)  # 3.5s remaining (>= 0.5s min provider timeout, < 5.0s + 0.5s)
    rt = _routing(query_type="COMPLEX_REASONING", pipeline=["advanced_llm", "verifier"])
    defect = ConfidenceAssessment(
        0.35, "heuristic", "failed", True, "Failed.", has_answer_quality_defect=True
    )
    dec = mgr.decide(
        assessment=defect,
        routing=rt,
        current_pipeline=rt.pipeline,
        budget=budget,
        budget_policy=BudgetPolicyConfig(),
    )
    assert dec.should_escalate is False
    assert dec.decision_reason_code == "budget_exhausted"


def test_e87_preserves_verifier_failure_metadata_without_primary_provider_fallback(tmp_path):
    class FailingVerifierComponent(ComputationalComponent):
        def capabilities(self) -> ComponentCapabilities:
            return ComponentCapabilities(
                name="verifier",
                component_type="verifier",
                description="Failing verifier stub",
                supports_tokens=False,
                model_name="broken_verifier",
                provider="local_python",
            )

        def is_available(self) -> tuple[bool, str | None]:
            return True, None

        def execute(self, context: dict) -> ComponentResult:
            return ComponentResult(
                component_name="verifier",
                status="failed",
                output_text="",
                latency_ms=5.0,
                cost_status="not_applicable",
                error_message="Internal verifier exception",
                error_code="verifier_crash",
                metadata={"verification_status": "partial", "signals": {"math_match": True}},
            )

    def handler(call, tracker):
        return _ok(tracker, call["model_name"], "15% of 2400 is 360.")

    manager, _repo, registry, provider, _clock = _make_env(tmp_path, handler, max_escalations=1)
    registry._components["verifier"] = FailingVerifierComponent()

    res = manager.execute_query(query="What is 15% of 2400?")
    assert res["status"] == "completed"
    # Verifier crash must NOT trigger primary LLM operational fallback or report verification='passed'
    assert res["escalation_count"] == 0
    assert len(provider.calls) == 1
    assert res["verification"] == "partial"
    assert "360" in res["answer"]

    # Also verify unavailable verifier component (is_available == (False, ...)) and budget-exhausted verifier
    class UnavailableVerifier(FailingVerifierComponent):
        def is_available(self) -> tuple[bool, str | None]:
            return False, "Verifier temporarily offline."

    mgr_u, _r_u, reg_u, prov_u, _clk_u = _make_env(tmp_path / "unavail_ver", handler, max_escalations=1)
    reg_u._components["verifier"] = UnavailableVerifier()
    res_u = mgr_u.execute_query(query="Compare microservices vs monoliths.")
    assert res_u["status"] == "completed"
    assert res_u["escalation_count"] == 0
    assert res_u["verification"] == "unverified"
    assert len(prov_u.calls) == 1

    # Also test verifier becoming missing from registry after routing (planned in pipeline)
    mgr_m, _r_m, reg_m, prov_m, _clk_m = _make_env(tmp_path / "missing_ver", handler, max_escalations=1)
    orig_route = mgr_m.router.route

    def route_then_drop(classification, **kwargs):
        decision = orig_route(classification, **kwargs)
        reg_m._components.pop("verifier", None)
        return decision

    mgr_m.router.route = route_then_drop
    res_m = mgr_m.execute_query(query="Compare microservices vs monoliths.")
    assert res_m["status"] == "completed"
    assert res_m["escalation_count"] == 0
    assert res_m["verification"] == "partial"
    assert any(e["component_name"] == "verifier" and e["error_code"] == "missing_component" for e in res_m["executions"])

    # Budget exhausted right after answer generation -> verifier skipped with structured budget metadata
    clk_ref: list[_FakeClock] = []

    def slow_answer_handler(call, tracker):
        clk_ref[0].advance(30.5)
        return _ok(tracker, call["model_name"], "Detailed comparison answer.")

    mgr_b, _r_b, _reg_b, prov_b, clk_b = _make_env(tmp_path / "budget_ver", slow_answer_handler, max_escalations=1)
    clk_ref.append(clk_b)
    res_b = mgr_b.execute_query(query="Compare microservices vs monoliths.")
    assert res_b["status"] == "completed"
    assert res_b["verification"] == "partial"
    assert res_b["escalation_count"] == 0
    assert len(prov_b.calls) == 1
    assert any(e["component_name"] == "verifier" and e["error_code"] == "budget_timeout" for e in res_b["executions"])


def test_e57_to_e60_e88_e103_to_e105_structured_corrective_feedback_and_bounds():
    # Head+tail preserves conclusion & numbers inside 1800-char limit
    long_intro = "Opening methodology overview. " + ("X" * 2000)
    tail_conclusion = " Final numeric answer: 106,152.02."
    raw_answer = long_intro + tail_conclusion

    # Mix operational timeout diagnostic with genuine numeric defect + malformed/oversized signals
    raw_issues = [
        "Answer states incorrect numerical conclusion 999.",
        "LLM verifier timed out after 5.0 seconds.",
        "Verification skipped due to insufficient budget.",
    ] + [f"Defect {i}: numeric mismatch details." for i in range(6)]

    auth_assessment = ConfidenceAssessment(
        confidence_score=0.35,
        confidence_method="heuristic_math_validation",
        verification_status="failed",
        should_escalate=True,
        explanation="Math failed + verifier timed out.",
        signals={
            "math_match": False,
            "query_term_coverage": 0.75,
            "llm_verifier_error": "Request timed out",
            "llm_verifier_notes": "Provider timeout occurred after 5.0s.",
            "llm_verifier_verdict": "HUGE_INVALID_" + ("Z" * 2000),
            "evidence_overlap_ratio": float("nan"),
        },
        verification_issues=list(raw_issues),
        has_answer_quality_defect=True,
        verification_unavailable=True,
    )

    corr = build_correction_context(
        previous_candidate_id="cand-1",
        previous_answer=raw_answer,
        verification_status="passed",  # Stale arg overridden by authoritative assessment!
        confidence_score=float("nan"),  # Non-finite arg overridden safely!
        verifier_metadata={"verification_status": "passed", "issues": raw_issues},
        assessment=auth_assessment,
    )

    assert corr.previous_candidate_id == "cand-1"
    assert corr.verification_status == "failed"
    assert corr.confidence_score == 0.35
    assert corr.correction_category == "verification_failure"
    assert corr.defect_category == "numeric_disagreement"
    assert corr.answer_truncated is True
    assert len(corr.previous_answer) <= MAX_PREVIOUS_ANSWER_CHARS
    assert "Opening methodology overview." in corr.previous_answer
    assert "106,152.02." in corr.previous_answer

    # Operational diagnostics must NOT contaminate verification_issues or signals
    joined_issues = " ".join(corr.verification_issues)
    assert "999" in joined_issues
    assert "timed out" not in joined_issues.lower()
    assert "insufficient budget" not in joined_issues.lower()
    assert "llm_verifier_error" not in corr.verification_signals
    assert "llm_verifier_notes" not in corr.verification_signals
    assert "llm_verifier_verdict" not in corr.verification_signals
    assert "evidence_overlap_ratio" not in corr.verification_signals

    # Enforce strict combined 3000-char payload limit including serialized signals
    sig_json = json.dumps(corr.verification_signals, sort_keys=True, ensure_ascii=False)
    total_chars = len(corr.previous_answer) + sum(len(i) for i in corr.verification_issues) + len(sig_json)
    assert total_chars <= MAX_TOTAL_CORRECTION_CHARS
    assert len(corr.verification_issues) <= MAX_VERIFICATION_ISSUES
    assert all(len(i) <= MAX_VERIFICATION_ISSUE_CHARS for i in corr.verification_issues)

    # Verify notes_truncated indicator when long valid notes are included
    notes_corr = build_correction_context(
        previous_candidate_id="cand-2",
        previous_answer="Short draft.",
        verification_status="failed",
        confidence_score=0.40,
        verifier_metadata={
            "issues": ["Missing trade-off comparison."],
            "signals": {"llm_verifier_completed": True, "llm_verifier_passed": False, "llm_verifier_notes": "N" * 900},
        },
    )
    assert notes_corr.notes_truncated is True
    assert len(notes_corr.verification_signals["llm_verifier_notes"]) <= MAX_VERIFIER_NOTES_CHARS

    # Prompt built by BaseLLMComponent keeps untrusted isolation and excludes operational error strings
    tracker = CostTracker(Path(__file__).resolve().parent.parent / "pricing.yaml")
    provider = _ScriptedProvider(tracker, lambda c, t: _ok(t, c["model_name"], "Fixed."))
    comp = BaseLLMComponent(
        component_name="advanced_llm",
        model_name="gemini-4-hydrogen",
        description="test",
        provider=provider,
        system_instruction="sys",
    )
    comp.execute(
        {
            "query": "Compute compound interest.",
            "escalation_category": "answer_quality",
            "correction_context": corr.to_dict(),
        }
    )
    built_prompt = provider.calls[0]["prompt"]
    assert "<PREVIOUS_CANDIDATE_ANSWER>" in built_prompt
    assert "<VERIFICATION_FINDINGS>" in built_prompt
    assert "numeric_disagreement" in built_prompt
    assert "timed out" not in built_prompt.lower()
