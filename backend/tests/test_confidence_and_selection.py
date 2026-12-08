"""Phase 3B.1 tests: evidence-based confidence assessment and task-aware candidate selection."""

from __future__ import annotations

import math

from backend.core.candidate_selector import CandidateSelector, ExecutionCandidate
from backend.core.confidence import (
    ConfidenceAssessment,
    ConfidenceEvaluator,
    coerce_optional_bool,
    coerce_unit_float,
)


def _cand(
    cid: str,
    attempt: int,
    *,
    query_type: str = "SIMPLE",
    ver_status: str = "passed",
    conf: float = 0.80,
    tier: str | None = "fast_llm",
    signals: dict | None = None,
    sup: dict | None = None,
    answer: str = "Valid candidate answer.",
) -> ExecutionCandidate:
    assessment = ConfidenceAssessment(
        confidence_score=conf,
        confidence_method="heuristic_test",
        verification_status=ver_status,
        should_escalate=(ver_status != "passed"),
        explanation="Test assessment.",
        signals=dict(signals or {}),
        model_tier=tier,
    )
    return ExecutionCandidate(
        candidate_id=cid,
        attempt_number=attempt,
        attempt_kind="primary" if attempt == 1 else "escalation",
        answer=answer,
        assessment=assessment,
        model_tier=tier,
        verification_status=ver_status,
        usable=bool(answer.strip()),
        supporting_evidence=dict(sup or {}),
        query_type=query_type,
    )


def test_no_model_tier_confidence_bias_across_query_types():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)
    scenarios = [
        (
            "SIMPLE",
            {"verification_status": "passed", "issues": [], "signals": {"query_term_coverage": 0.8}},
            False,
            False,
        ),
        (
            "COMPLEX_REASONING",
            {
                "verification_status": "passed",
                "issues": [],
                "signals": {
                    "query_term_coverage": 0.85,
                    "llm_verifier_completed": True,
                    "llm_verifier_passed": True,
                },
            },
            False,
            False,
        ),
        (
            "CALCULATION",
            {"verification_status": "passed", "issues": [], "signals": {"query_term_coverage": 0.9, "math_match": True}},
            True,
            False,
        ),
        (
            "DOCUMENT_RETRIEVAL",
            {
                "verification_status": "passed",
                "issues": [],
                "signals": {
                    "query_term_coverage": 0.75,
                    "evidence_overlap_ratio": 0.55,
                    "top_retrieval_score": 0.82,
                },
            },
            False,
            True,
        ),
    ]

    for qtype, meta, calc_ok, rag_ok in scenarios:
        fast_res = ev.evaluate(
            query_type=qtype,
            answer="Consistent substantive answer.",
            verifier_metadata=meta,
            used_model_tier="fast_llm",
            calculator_succeeded=calc_ok,
            rag_succeeded=rag_ok,
        )
        adv_res = ev.evaluate(
            query_type=qtype,
            answer="Consistent substantive answer.",
            verifier_metadata=meta,
            used_model_tier="advanced_llm",
            calculator_succeeded=calc_ok,
            rag_succeeded=rag_ok,
        )
        assert fast_res.confidence_score == adv_res.confidence_score, qtype
        assert fast_res.score == adv_res.score
        assert fast_res.model_tier == "fast_llm"
        assert adv_res.model_tier == "advanced_llm"
        assert "uncalibrated" in fast_res.explanation.lower()


def test_calculator_only_not_penalized_and_availability_not_correctness():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)

    # Calculator-only with confirmed output scores strongly
    calc_only = ev.evaluate(
        query_type="CALCULATION",
        answer="Result: 360",
        verifier_metadata={"verification_status": "passed", "issues": [], "signals": {"math_match": True, "query_term_coverage": 0.8}},
        used_model_tier=None,
        calculator_succeeded=True,
        calculator_answer_confirmed=True,
    )
    assert calc_only.verification_status == "passed"
    assert calc_only.confidence_score >= 0.80

    # Calculator availability alone with unverified LLM answer does NOT imply correctness
    unverified_llm = ev.evaluate(
        query_type="CALCULATION",
        answer="The answer might be something else.",
        verifier_metadata=None,
        used_model_tier="advanced_llm",
        calculator_succeeded=True,
        calculator_answer_confirmed=False,
        verification_required=True,
    )
    assert unverified_llm.confidence_score < 0.65
    assert "insufficient_supporting_evidence" in unverified_llm.assessment_reason_codes
    assert "deterministic_numeric_agreement" not in unverified_llm.evidence_categories_used

    # Failed numeric check cannot be overridden by LLM verifier approval + full query coverage
    contradiction = ev.evaluate(
        query_type="CALCULATION",
        answer="15% of 2400 is 999.",
        verifier_metadata={
            "verification_status": "passed",  # even if corrupted upstream, math_match=False must fail
            "issues": [],
            "signals": {"math_match": False, "query_term_coverage": 1.0, "llm_verifier_passed": True},
        },
        used_model_tier="advanced_llm",
        calculator_succeeded=True,
    )
    assert contradiction.verification_status == "failed"
    assert contradiction.confidence_score <= 0.45
    assert contradiction.has_answer_quality_defect is True
    assert "demonstrated_incorrectness" in contradiction.assessment_reason_codes


def test_document_retrieval_evidence_and_missing_retrieval_distinguished():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)

    grounded = ev.evaluate(
        query_type="DOCUMENT_RETRIEVAL",
        answer="Revenue reached $14.2 million in FY2026.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {"query_term_coverage": 0.8, "evidence_overlap_ratio": 0.6, "top_retrieval_score": 0.85},
        },
        used_model_tier="fast_llm",
        rag_succeeded=True,
    )
    assert "retrieved_document_grounding" in grounded.evidence_categories_used
    assert "lexical_grounding_does_not_prove_factual_correctness" in grounded.confidence_limitations
    assert grounded.confidence_score >= 0.65

    # Missing retrieval must NOT be represented as successful document grounding
    missing_rag = ev.evaluate(
        query_type="DOCUMENT_RETRIEVAL",
        answer="Revenue was probably $14 million.",
        verifier_metadata={"verification_status": "unverified", "issues": [], "signals": {"query_term_coverage": 0.8}},
        used_model_tier="advanced_llm",
        rag_succeeded=False,
        verification_required=True,
    )
    assert "retrieved_document_grounding" not in missing_rag.evidence_categories_used
    assert "missing_retrieval_evidence" in missing_rag.confidence_limitations
    assert "insufficient_supporting_evidence" in missing_rag.assessment_reason_codes
    assert missing_rag.confidence_score < 0.65


def test_defensive_signal_validation_handles_malformed_inputs():
    # Helper checks
    assert coerce_unit_float(None, default=0.5) == (0.5, False)
    assert coerce_unit_float(True, default=0.0) == (0.0, True)
    assert coerce_unit_float("not-a-num", default=0.0) == (0.0, True)
    assert coerce_unit_float(float("nan"), default=0.0) == (0.0, True)
    assert coerce_unit_float(float("inf"), default=0.0) == (0.0, True)
    assert coerce_unit_float(float("-inf"), default=0.0) == (0.0, True)
    assert coerce_unit_float(-0.2, default=0.0) == (0.0, True)
    assert coerce_unit_float(99.0, default=0.0) == (0.0, True)
    assert coerce_optional_bool("false") == (None, True)
    assert coerce_optional_bool(1) == (None, True)
    assert coerce_optional_bool(False) == (False, False)

    ev = ConfidenceEvaluator(confidence_threshold=0.65)
    malformed = ev.evaluate(
        query_type="DOCUMENT_RETRIEVAL",
        answer="Answer text.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 99.0,
                "evidence_overlap_ratio": float("nan"),
                "top_retrieval_score": float("inf"),
                "math_match": "false",
                "llm_verifier_passed": "yes",
            },
        },
        used_model_tier="fast_llm",
        rag_succeeded=True,
    )
    valid_baseline = ev.evaluate(
        query_type="DOCUMENT_RETRIEVAL",
        answer="Answer text.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {"query_term_coverage": 0.5, "evidence_overlap_ratio": 0.5, "top_retrieval_score": 0.5},
        },
        used_model_tier="fast_llm",
        rag_succeeded=True,
    )
    assert math.isfinite(malformed.confidence_score)
    assert 0.0 <= malformed.confidence_score <= 0.99
    # Malformed signals must NOT become strong positive evidence
    assert malformed.confidence_score < valid_baseline.confidence_score
    assert any(lim.startswith("malformed_signal:") for lim in malformed.confidence_limitations)


def test_structured_confidence_distinguishes_all_five_outcomes():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)

    # 1. Demonstrated incorrectness
    defect = ev.evaluate(
        query_type="CALCULATION",
        answer="Wrong 999.",
        verifier_metadata={"verification_status": "failed", "issues": ["Numeric mismatch"], "signals": {"math_match": False}},
        used_model_tier="fast_llm",
        calculator_succeeded=True,
    )
    assert defect.has_answer_quality_defect is True
    assert defect.verification_unavailable is False
    assert defect.verification_issues == ["Numeric mismatch"]
    assert "demonstrated_incorrectness" in defect.assessment_reason_codes

    # 2. Operational verification failure (unavailable/skipped/error) — NOT an answer-quality defect
    op_fail = ev.evaluate(
        query_type="COMPLEX_REASONING",
        answer="Detailed analysis.",
        verifier_metadata={
            "verification_status": "partial",
            "issues": [],
            "signals": {"query_term_coverage": 0.8, "llm_verifier_error": "timeout"},
        },
        used_model_tier="fast_llm",
        verification_required=True,
    )
    assert op_fail.has_answer_quality_defect is False
    assert op_fail.verification_unavailable is True
    assert "operational_verification_failure" in op_fail.assessment_reason_codes
    assert "incomplete_verification" in op_fail.assessment_reason_codes
    assert op_fail.verification_issues == []  # never invented

    # 3. Incomplete verification (UNCERTAIN verdict, infrastructure worked)
    incomplete = ev.evaluate(
        query_type="VERIFICATION_REQUIRED",
        answer="Claim appears plausible.",
        verifier_metadata={
            "verification_status": "partial",
            "issues": [],
            "signals": {"query_term_coverage": 0.7, "llm_verifier_verdict": "UNCERTAIN", "llm_verifier_inconclusive": True},
        },
        used_model_tier="fast_llm",
        verification_required=True,
    )
    assert incomplete.has_answer_quality_defect is False
    assert incomplete.verification_unavailable is False
    assert incomplete.verification_completeness == "partial"
    assert "incomplete_verification" in incomplete.assessment_reason_codes

    # 4. Successful heuristic verification
    success = ev.evaluate(
        query_type="COMPLEX_REASONING",
        answer="Comprehensive balanced analysis.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {"query_term_coverage": 0.9, "llm_verifier_completed": True, "llm_verifier_passed": True},
        },
        used_model_tier="fast_llm",
        verification_required=True,
    )
    assert success.has_answer_quality_defect is False
    assert success.verification_unavailable is False
    assert success.verification_completeness == "complete"
    assert "successful_heuristic_verification" in success.assessment_reason_codes
    assert "llm_assisted_verification_not_independent_proof" in success.confidence_limitations
    d = success.to_dict()
    assert set(
        (
            "confidence_score",
            "confidence_method",
            "verification_status",
            "should_escalate",
            "explanation",
            "signals",
            "evidence_categories_used",
            "verification_completeness",
            "verification_issues",
            "confidence_limitations",
            "assessment_reason_codes",
            "has_answer_quality_defect",
            "verification_unavailable",
            "model_tier",
        )
    ).issubset(d.keys())


def test_task_aware_candidate_selection_calculation_and_rag():
    # 1) CALCULATION: confirmed numeric agreement outranks LLM-only approval
    sel_calc = CandidateSelector()
    c_llm_only = _cand(
        "cand-1",
        1,
        query_type="CALCULATION",
        ver_status="passed",
        conf=0.88,
        tier="advanced_llm",
        signals={"llm_verifier_passed": True, "query_term_coverage": 0.9},
        sup={"has_calculator_output": True, "calculator_answer_confirmed": False},
    )
    c_math_confirmed = _cand(
        "cand-2",
        2,
        query_type="CALCULATION",
        ver_status="passed",
        conf=0.82,
        tier="fast_llm",
        signals={"math_match": True, "query_term_coverage": 0.8},
        sup={"has_calculator_output": True, "calculator_answer_confirmed": True},
    )
    sel_calc.evaluate_candidate(c_llm_only)
    sel_calc.evaluate_candidate(c_math_confirmed)
    assert sel_calc.best is c_math_confirmed

    # 2) DOCUMENT_RETRIEVAL: meaningful RAG grounding outranks unrelated numeric signals
    sel_rag = CandidateSelector()
    c_unrelated_math = _cand(
        "cand-1",
        1,
        query_type="DOCUMENT_RETRIEVAL",
        ver_status="passed",
        conf=0.80,
        tier="advanced_llm",
        signals={"math_match": True, "evidence_overlap_ratio": 0.10, "top_retrieval_score": 0.20, "query_term_coverage": 0.7},
        sup={"has_calculator_output": False, "has_retrieved_chunks": True},
    )
    c_strong_rag = _cand(
        "cand-2",
        2,
        query_type="DOCUMENT_RETRIEVAL",
        ver_status="passed",
        conf=0.84,
        tier="fast_llm",
        signals={"evidence_overlap_ratio": 0.65, "top_retrieval_score": 0.78, "query_term_coverage": 0.7},
        sup={"has_calculator_output": False, "has_retrieved_chunks": True},
    )
    sel_rag.evaluate_candidate(c_unrelated_math)
    sel_rag.evaluate_candidate(c_strong_rag)
    assert sel_rag.best is c_strong_rag


def test_task_aware_candidate_selection_unrelated_signals_and_malformed_ranking():
    # Unrelated RAG signals on CALCULATION without retrieved chunks must NOT boost rank
    sel = CandidateSelector()
    c1 = _cand(
        "cand-1",
        1,
        query_type="CALCULATION",
        ver_status="passed",
        conf=0.85,
        tier="fast_llm",
        signals={"math_match": True, "query_term_coverage": 0.8},
        sup={"has_calculator_output": True, "has_retrieved_chunks": False},
    )
    c2 = _cand(
        "cand-2",
        2,
        query_type="CALCULATION",
        ver_status="passed",
        conf=0.85,
        tier="advanced_llm",
        signals={"math_match": True, "evidence_overlap_ratio": 0.99, "query_term_coverage": 0.8},
        sup={"has_calculator_output": True, "has_retrieved_chunks": False},
    )
    sel.evaluate_candidate(c1)
    sel.evaluate_candidate(c2)
    assert sel.best is c1  # tie preserved for earlier attempt

    # Malformed ranking signals must never raise or inflate rank over valid evidence
    sel_mal = CandidateSelector()
    c_valid = _cand(
        "cand-1",
        1,
        query_type="DOCUMENT_RETRIEVAL",
        ver_status="passed",
        conf=0.75,
        tier="fast_llm",
        signals={"evidence_overlap_ratio": 0.50, "top_retrieval_score": 0.60, "query_term_coverage": 0.60},
        sup={"has_retrieved_chunks": True},
    )
    c_malformed = _cand(
        "cand-2",
        2,
        query_type="DOCUMENT_RETRIEVAL",
        ver_status="passed",
        conf=float("nan"),  # malformed NaN confidence
        tier="advanced_llm",
        signals={
            "evidence_overlap_ratio": 99.0,  # out-of-range
            "top_retrieval_score": -5.0,     # negative
            "query_term_coverage": "bad",    # invalid string
            "llm_verifier_passed": "yes",    # invalid bool type
        },
        sup={"has_retrieved_chunks": True},
    )
    sel_mal.evaluate_candidate(c_valid)
    sel_mal.evaluate_candidate(c_malformed)
    assert sel_mal.best is c_valid
    summary = sel_mal.finalize()
    assert summary["selected_candidate_id"] == "cand-1"
    assert math.isfinite(summary["selected_confidence_score"])


# ---------------------------------------------------------------------------
# Phase 3B.1 Confidence Reliability Correction Regression Tests (E74-E80)
# ---------------------------------------------------------------------------


def test_e74_completed_vs_explicitly_incomplete_verifier_pass():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)
    completed = ev.evaluate(
        query_type="COMPLEX_REASONING",
        answer="Structured multi-step comparison.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 0.8,
                "llm_verifier_requested": True,
                "llm_verifier_completed": True,
                "llm_verifier_passed": True,
                "llm_verifier_verdict": "PASS",
            },
        },
        used_model_tier="fast_llm",
        verification_required=True,
    )
    assert math.isclose(completed.confidence_score, (0.73 + 0.68 + 0.86) / 3)
    assert completed.verification_status == "passed"
    assert completed.verification_completeness == "complete"
    assert "llm_assisted_verification" in completed.evidence_categories_used
    assert "successful_heuristic_verification" in completed.assessment_reason_codes
    assert "llm_assisted_verification_not_independent_proof" in completed.confidence_limitations

    # Exact E74 reproduction: incomplete verifier with PASS must NOT get 0.757 or passed status
    incomplete = ev.evaluate(
        query_type="COMPLEX_REASONING",
        answer="Structured multi-step comparison.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 0.8,
                "llm_verifier_requested": True,
                "llm_verifier_completed": False,
                "llm_verifier_passed": True,
                "llm_verifier_verdict": "PASS",
            },
        },
        used_model_tier="fast_llm",
        verification_required=True,
    )
    assert incomplete.confidence_score <= 0.60
    assert incomplete.confidence_score < 0.65
    assert incomplete.verification_status == "partial"
    assert incomplete.verification_completeness != "complete"
    assert incomplete.should_escalate is True
    assert "llm_assisted_verification" not in incomplete.evidence_categories_used
    assert "successful_heuristic_verification" not in incomplete.assessment_reason_codes
    assert "llm_verifier_explicitly_incomplete" in incomplete.confidence_limitations
    assert "contradictory_llm_verifier_metadata" in incomplete.confidence_limitations
    assert incomplete.signals.get("llm_verifier_passed") is None


def test_e74_malformed_and_missing_verifier_completion_cannot_establish_pass():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)

    for bad_completed in ("yes", "true", 1, 10**400):
        res = ev.evaluate(
            query_type="COMPLEX_REASONING",
            answer="Detailed explanation.",
            verifier_metadata={
                "verification_status": "passed",
                "issues": [],
                "signals": {
                    "query_term_coverage": 0.8,
                    "llm_verifier_completed": bad_completed,
                    "llm_verifier_passed": True,
                },
            },
            used_model_tier="advanced_llm",
            verification_required=True,
        )
        assert res.verification_status != "passed"
        assert res.confidence_score <= 0.60
        assert res.should_escalate is True
        assert "malformed_signal:llm_verifier_completed" in res.confidence_limitations
        assert "llm_assisted_verification" not in res.evidence_categories_used
        assert res.signals.get("llm_verifier_completed") is None
        assert res.signals.get("llm_verifier_passed") is None

    # Missing completion signal is distinguished from explicit non-completion
    missing_completion = ev.evaluate(
        query_type="VERIFICATION_REQUIRED",
        answer="Detailed explanation.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 0.8,
                "llm_verifier_passed": True,
            },
        },
        used_model_tier="fast_llm",
        verification_required=True,
    )
    assert missing_completion.verification_status == "partial"
    assert missing_completion.confidence_score <= 0.60
    assert "llm_verifier_completion_missing" in missing_completion.confidence_limitations
    assert "llm_verifier_explicitly_incomplete" not in missing_completion.confidence_limitations
    assert "llm_assisted_verification" not in missing_completion.evidence_categories_used

    # Independently established deterministic verification on CALCULATION stays passed
    calc_det = ev.evaluate(
        query_type="CALCULATION",
        answer="15% of 2400 is 360.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 0.8,
                "math_match": True,
                "llm_verifier_completed": False,
                "llm_verifier_passed": True,
            },
        },
        used_model_tier="fast_llm",
        calculator_succeeded=True,
        verification_required=True,
    )
    assert calc_det.verification_status == "passed"
    assert "deterministic_numeric_agreement" in calc_det.evidence_categories_used
    assert "llm_assisted_verification" not in calc_det.evidence_categories_used


def test_e75_confirmed_vs_unconfirmed_calculator_and_generic_passed():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)

    # Exact E75 case 1: confirmed calculator-only answer
    confirmed = ev.evaluate(
        query_type="CALCULATION",
        answer="Result: 360",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {"query_term_coverage": 0.8},
        },
        used_model_tier=None,
        calculator_succeeded=True,
        calculator_answer_confirmed=True,
        verification_required=True,
    )
    assert confirmed.confidence_score == 0.84
    assert confirmed.verification_status == "passed"
    assert "deterministic_numeric_agreement" in confirmed.evidence_categories_used

    # Exact E75 case 2: unconfirmed calculator-only answer with generic passed status
    unconfirmed = ev.evaluate(
        query_type="CALCULATION",
        answer="Unconfirmed calculation narrative.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {"query_term_coverage": 0.8},
        },
        used_model_tier=None,
        calculator_succeeded=True,
        calculator_answer_confirmed=False,
        verification_required=True,
    )
    assert unconfirmed.confidence_score < 0.65
    assert unconfirmed.verification_status == "partial"
    assert "deterministic_numeric_agreement" not in unconfirmed.evidence_categories_used
    assert "confirmed as deterministic" not in unconfirmed.explanation.lower()
    assert "insufficient_supporting_evidence" in unconfirmed.assessment_reason_codes
    assert "demonstrated_incorrectness" not in unconfirmed.assessment_reason_codes
    assert unconfirmed.has_answer_quality_defect is False

    # Generic passed status on LLM calculation without math_match or confirmed calc output
    generic_llm_calc = ev.evaluate(
        query_type="CALCULATION",
        answer="The total might be 360.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {"query_term_coverage": 0.9},
        },
        used_model_tier="fast_llm",
        calculator_succeeded=True,
        calculator_answer_confirmed=False,
        verification_required=True,
    )
    assert generic_llm_calc.verification_status == "partial"
    assert generic_llm_calc.confidence_score < 0.65
    assert "deterministic_numeric_agreement" not in generic_llm_calc.evidence_categories_used
    assert "successful_heuristic_verification" not in generic_llm_calc.assessment_reason_codes

    # Existing partial verification is NOT overridden to passed even when calc output exists
    partial_kept = ev.evaluate(
        query_type="CALCULATION",
        answer="Result: 360",
        verifier_metadata={"verification_status": "partial", "issues": [], "signals": {"query_term_coverage": 0.8}},
        used_model_tier=None,
        calculator_succeeded=True,
        calculator_answer_confirmed=True,
        verification_required=True,
    )
    assert partial_kept.verification_status == "partial"
    assert partial_kept.confidence_score <= 0.60


def test_e75_numeric_disagreement_overrides_llm_approval_and_calc_confirmation():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)
    disagreed = ev.evaluate(
        query_type="CALCULATION",
        answer="15% of 2400 is 999.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "math_match": False,
                "query_term_coverage": 1.0,
                "llm_verifier_completed": True,
                "llm_verifier_passed": True,
                "llm_verifier_verdict": "PASS",
            },
        },
        used_model_tier="advanced_llm",
        calculator_succeeded=True,
        calculator_answer_confirmed=True,
        verification_required=True,
    )
    assert disagreed.verification_status == "failed"
    assert disagreed.confidence_score <= 0.45
    assert disagreed.has_answer_quality_defect is True
    assert disagreed.should_escalate is True
    assert "demonstrated_incorrectness" in disagreed.assessment_reason_codes
    assert "successful_heuristic_verification" not in disagreed.assessment_reason_codes


def test_e76_operational_failures_vs_answer_defects_and_coexistence():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)

    # Exact E76 reproduction: verifier timeout (even with timeout text in issues) -> operational only
    timeout_res = ev.evaluate(
        query_type="COMPLEX_REASONING",
        answer="Detailed architecture analysis.",
        verifier_metadata={
            "verification_status": "partial",
            "issues": ["LLM verifier timed out after 5.0 seconds."],
            "signals": {
                "query_term_coverage": 0.8,
                "llm_verifier_completed": False,
                "llm_verifier_error": "Request timed out",
                "llm_verifier_error_code": "timeout",
            },
        },
        used_model_tier="advanced_llm",
        verification_required=True,
    )
    assert timeout_res.verification_status == "partial"
    assert timeout_res.verification_unavailable is True
    assert timeout_res.has_answer_quality_defect is False
    assert "demonstrated_incorrectness" not in timeout_res.assessment_reason_codes
    assert "operational_verification_failure" in timeout_res.assessment_reason_codes
    assert "incomplete_verification" in timeout_res.assessment_reason_codes
    assert timeout_res.verification_issues == ["LLM verifier timed out after 5.0 seconds."]
    assert timeout_res.confidence_score <= 0.60

    # Skipped / budget / malformed verifier issues do NOT establish incorrectness
    for sigs, issue_msg in (
        ({"llm_verifier_completed": False, "llm_verifier_skipped": "provider_unavailable"}, "Verification skipped: provider unavailable."),
        ({"llm_verifier_completed": False, "llm_verifier_skipped": "insufficient_budget"}, "Insufficient budget for LLM verification."),
        ({"llm_verifier_completed": False, "llm_verifier_malformed": True, "llm_verifier_verdict": "MALFORMED"}, "LLM verifier returned malformed verdict."),
    ):
        op_only = ev.evaluate(
            query_type="VERIFICATION_REQUIRED",
            answer="Reasonable candidate answer.",
            verifier_metadata={"verification_status": "partial", "issues": [issue_msg], "signals": {"query_term_coverage": 0.8, **sigs}},
            used_model_tier="fast_llm",
            verification_required=True,
        )
        assert op_only.has_answer_quality_defect is False
        assert op_only.verification_unavailable is True
        assert "demonstrated_incorrectness" not in op_only.assessment_reason_codes
        assert op_only.verification_issues == [issue_msg]

    # Completed verifier FAIL verdict DOES establish answer defect even with passed status
    llm_fail = ev.evaluate(
        query_type="COMPLEX_REASONING",
        answer="Flawed answer.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 0.9,
                "llm_verifier_completed": True,
                "llm_verifier_passed": False,
                "llm_verifier_verdict": "FAIL",
            },
        },
        used_model_tier="fast_llm",
        verification_required=True,
    )
    assert llm_fail.verification_status == "failed"
    assert llm_fail.verification_completeness == "failed"
    assert llm_fail.has_answer_quality_defect is True
    assert "demonstrated_incorrectness" in llm_fail.assessment_reason_codes
    assert llm_fail.confidence_score <= 0.45
    assert llm_fail.should_escalate is True

    # Simultaneous numeric disagreement AND operational verifier failure
    both = ev.evaluate(
        query_type="CALCULATION",
        answer="15% of 2400 is 999.",
        verifier_metadata={
            "verification_status": "failed",
            "issues": ["Answer states incorrect result 999.", "LLM verifier timed out."],
            "signals": {
                "math_match": False,
                "query_term_coverage": 0.8,
                "llm_verifier_completed": False,
                "llm_verifier_error": "timeout",
            },
        },
        used_model_tier="fast_llm",
        calculator_succeeded=True,
        verification_required=True,
    )
    assert both.verification_status == "failed"
    assert both.has_answer_quality_defect is True
    assert both.verification_unavailable is True
    assert "demonstrated_incorrectness" in both.assessment_reason_codes
    assert "operational_verification_failure" in both.assessment_reason_codes
    assert both.verification_issues == ["Answer states incorrect result 999.", "LLM verifier timed out."]


def test_e77_to_e80_consistency_overflow_signal_propagation_and_task_relevance():
    ev = ConfidenceEvaluator(confidence_threshold=0.65)

    # E78: Extremely large integer signals must not raise OverflowError
    assert coerce_unit_float(10**400, default=0.0) == (0.0, True)
    assert coerce_unit_float(-(10**400), default=0.0) == (0.0, True)

    overflow_res = ev.evaluate(
        query_type="DOCUMENT_RETRIEVAL",
        answer="Document summary.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 10**5000,
                "evidence_overlap_ratio": 10**400,
                "top_retrieval_score": float("inf"),
                "math_match": 1,
                "llm_verifier_passed": True,
                "llm_verifier_completed": False,
                "llm_verifier_notes": "Keep diagnostic note",
                "custom_trace_tag": "trace-42",
            },
        },
        used_model_tier="fast_llm",
        rag_succeeded=True,
        verification_required=True,
    )
    assert math.isfinite(overflow_res.confidence_score)
    assert "malformed_signal:query_term_coverage" in overflow_res.confidence_limitations
    assert "malformed_signal:evidence_overlap_ratio" in overflow_res.confidence_limitations
    assert "malformed_signal:top_retrieval_score" in overflow_res.confidence_limitations
    assert "malformed_signal:math_match" in overflow_res.confidence_limitations

    # E79: Malformed & uncompleted positive signals cannot propagate downstream, while diagnostics survive
    assert overflow_res.signals["query_term_coverage"] is None
    assert overflow_res.signals["evidence_overlap_ratio"] is None
    assert overflow_res.signals["top_retrieval_score"] is None
    assert overflow_res.signals["math_match"] is None
    assert overflow_res.signals["llm_verifier_passed"] is None
    assert overflow_res.signals["llm_verifier_notes"] == "Keep diagnostic note"
    assert overflow_res.signals["custom_trace_tag"] == "trace-42"
    # Consistency check (E77): unavailable/incomplete check cannot be reported complete
    assert overflow_res.verification_completeness != "complete"
    assert "successful_heuristic_verification" not in overflow_res.assessment_reason_codes

    # E80: Unrelated numeric / retrieval signals cannot inflate task-specific confidence
    plain_rag_missing = ev.evaluate(
        query_type="DOCUMENT_RETRIEVAL",
        answer="Answer without retrieval.",
        verifier_metadata={"verification_status": "unverified", "issues": [], "signals": {"query_term_coverage": 0.8}},
        used_model_tier="fast_llm",
        rag_succeeded=False,
        verification_required=True,
    )
    polluted_rag_missing = ev.evaluate(
        query_type="DOCUMENT_RETRIEVAL",
        answer="Answer without retrieval.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 0.8,
                "math_match": True,
                "evidence_overlap_ratio": 0.99,
                "top_retrieval_score": 0.99,
            },
        },
        used_model_tier="fast_llm",
        rag_succeeded=False,
        calculator_succeeded=False,
        verification_required=True,
    )
    assert polluted_rag_missing.confidence_score == plain_rag_missing.confidence_score
    assert polluted_rag_missing.verification_status != "passed"
    assert "deterministic_numeric_agreement" not in polluted_rag_missing.evidence_categories_used
    assert "retrieved_document_grounding" not in polluted_rag_missing.evidence_categories_used

    plain_simple = ev.evaluate(
        query_type="SIMPLE",
        answer="Simple fact.",
        verifier_metadata={"verification_status": "passed", "issues": [], "signals": {"query_term_coverage": 0.8}},
        used_model_tier="fast_llm",
    )
    polluted_simple = ev.evaluate(
        query_type="SIMPLE",
        answer="Simple fact.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 0.8,
                "math_match": True,
                "evidence_overlap_ratio": 0.99,
                "top_retrieval_score": 0.99,
            },
        },
        used_model_tier="fast_llm",
        calculator_succeeded=False,
        rag_succeeded=False,
    )
    assert polluted_simple.confidence_score == plain_simple.confidence_score
    assert polluted_simple.evidence_categories_used == plain_simple.evidence_categories_used

    # Legitimate mixed-tool evidence IS preserved on COMPLEX_REASONING
    mixed = ev.evaluate(
        query_type="COMPLEX_REASONING",
        answer="Grounded analysis with verified calculation 360.",
        verifier_metadata={
            "verification_status": "passed",
            "issues": [],
            "signals": {
                "query_term_coverage": 0.85,
                "math_match": True,
                "evidence_overlap_ratio": 0.65,
                "top_retrieval_score": 0.80,
                "llm_verifier_completed": True,
                "llm_verifier_passed": True,
            },
        },
        used_model_tier="advanced_llm",
        calculator_succeeded=True,
        rag_succeeded=True,
        verification_required=True,
    )
    assert mixed.verification_status == "passed"
    assert mixed.verification_completeness == "complete"
    assert "deterministic_numeric_agreement" in mixed.evidence_categories_used
    assert "retrieved_document_grounding" in mixed.evidence_categories_used
    assert "llm_assisted_verification" in mixed.evidence_categories_used


# ---------------------------------------------------------------------------
# Phase 3B.1 Candidate Selection Reliability Correction Regression Tests
# (E54, E55, E81-E85)
# ---------------------------------------------------------------------------


def test_e54_empty_whitespace_candidate_rejected_and_not_counted_usable():
    sel = CandidateSelector()
    valid = _cand(
        "cand-1",
        1,
        query_type="SIMPLE",
        ver_status="passed",
        conf=0.80,
        answer="Valid substantive answer.",
    )
    whitespace_usable = _cand(
        "cand-2",
        2,
        query_type="SIMPLE",
        ver_status="passed",
        conf=0.90,
        answer="   \n\t  ",
    )
    whitespace_usable.usable = True  # Explicitly simulate inconsistent caller flag

    sel.evaluate_candidate(valid)
    sel.evaluate_candidate(whitespace_usable)

    assert sel.best is valid
    assert whitespace_usable.usable is False
    trace = sel.finalize()
    assert trace["selected_candidate_id"] == "cand-1"
    c1_entry, c2_entry = trace["candidates"]
    assert c1_entry["usable"] is True
    assert "sole usable candidate" in c1_entry["selection_reason"].lower()
    assert "other usable" not in c1_entry["selection_reason"].lower()
    assert c2_entry["usable"] is False
    assert c2_entry["selected"] is False
    assert "empty" in c2_entry["selection_reason"].lower()


def test_e55_conflicting_verification_statuses_use_assessment_without_upgrade():
    # Exact E55 reproduction:
    # Cand A: candidate=partial, assessment=partial
    # Cand B: candidate=passed, assessment=failed -> Cand A must win!
    sel = CandidateSelector()
    cand_a = _cand(
        "cand-a",
        1,
        query_type="COMPLEX_REASONING",
        ver_status="partial",
        conf=0.60,
        tier="fast_llm",
        answer="Partial valid draft.",
    )
    cand_b_assess = ConfidenceAssessment(
        confidence_score=0.40,
        confidence_method="heuristic_test",
        verification_status="failed",
        should_escalate=True,
        explanation="Failed assessment.",
        signals={"query_term_coverage": 0.9},
        model_tier="advanced_llm",
    )
    cand_b = ExecutionCandidate(
        candidate_id="cand-b",
        attempt_number=2,
        attempt_kind="escalation",
        answer="Incorrect advanced answer.",
        assessment=cand_b_assess,
        model_tier="advanced_llm",
        verification_status="passed",  # Stale/conflicting candidate status
        usable=True,
        query_type="COMPLEX_REASONING",
    )

    sel.evaluate_candidate(cand_a)
    sel.evaluate_candidate(cand_b)

    assert sel.best is cand_a
    assert cand_b.verification_status == "failed"
    trace = sel.finalize()
    assert trace["selected_candidate_id"] == "cand-a"
    assert trace["selected_verification_status"] == "partial"
    assert trace["candidates"][1]["verification_status"] == "failed"
    assert any("verification_status_mismatch" in item for item in trace["candidates"][1]["metadata_inconsistencies"])

    # Unknown/malformed verification status cannot receive 'passed' rank (rank=4)
    sel_unk = CandidateSelector()
    c_partial = _cand("cand-1", 1, query_type="SIMPLE", ver_status="partial", conf=0.60, answer="Partial.")
    c_bogus = _cand("cand-2", 2, query_type="SIMPLE", ver_status="totally_valid_ok", conf=0.95, answer="Bogus status.")
    sel_unk.evaluate_candidate(c_partial)
    sel_unk.evaluate_candidate(c_bogus)
    assert sel_unk.best is c_partial
    trace_unk = sel_unk.finalize()
    assert trace_unk["candidates"][1]["verification_status"] == "unverified"
    assert trace_unk["selected_verification_status"] == "partial"


def test_e81_llm_verifier_ranking_credit_requires_strict_completion_across_categories():
    sel = CandidateSelector()
    qtypes = ("SIMPLE", "CALCULATION", "DOCUMENT_RETRIEVAL", "COMPLEX_REASONING", "VERIFICATION_REQUIRED")

    for qt in qtypes:
        c_true = _cand(
            "c-true",
            1,
            query_type=qt,
            signals={"llm_verifier_completed": True, "llm_verifier_passed": True},
        )
        c_false = _cand(
            "c-false",
            2,
            query_type=qt,
            signals={"llm_verifier_completed": False, "llm_verifier_passed": True},
        )
        c_missing = _cand(
            "c-missing",
            3,
            query_type=qt,
            signals={"llm_verifier_passed": True},
        )
        c_malformed = _cand(
            "c-malformed",
            4,
            query_type=qt,
            signals={"llm_verifier_completed": "invalid", "llm_verifier_passed": True},
        )
        c_err = _cand(
            "c-err",
            5,
            query_type=qt,
            signals={"llm_verifier_completed": True, "llm_verifier_passed": True, "llm_verifier_error": "timeout"},
        )
        c_skip = _cand(
            "c-skip",
            6,
            query_type=qt,
            signals={"llm_verifier_completed": True, "llm_verifier_passed": True, "llm_verifier_skipped": "budget"},
        )
        c_inconc = _cand(
            "c-inconc",
            7,
            query_type=qt,
            signals={"llm_verifier_completed": True, "llm_verifier_passed": True, "llm_verifier_verdict": "UNCERTAIN"},
        )

        # In every category, c_true gets strict LLM PASS credit (1), all others get 0
        key_true = sel.comparison_key(c_true, policy_query_type=qt)
        for bad in (c_false, c_missing, c_malformed, c_err, c_skip, c_inconc):
            key_bad = sel.comparison_key(bad, policy_query_type=qt)
            assert key_true[1:5] > key_bad[1:5], (qt, bad.candidate_id)

        # Verify c_true beats an earlier incomplete PASS candidate in full selector evaluation
        pair_sel = CandidateSelector(query_type=qt)
        pair_sel.evaluate_candidate(c_false)
        pair_sel.evaluate_candidate(c_true)
        assert pair_sel.best is c_true, qt


def test_e82_e83_tool_evidence_validation_numeric_disagreement_and_simple_gating():
    # Missing & malformed calculator execution flags cannot establish agreement
    sel_calc = CandidateSelector(query_type="CALCULATION")
    c_missing_calc = _cand(
        "cand-1",
        1,
        query_type="CALCULATION",
        conf=0.85,
        signals={"math_match": True, "query_term_coverage": 0.8},
        sup={"calculator_answer_confirmed": True},  # has_calculator_output omitted
    )
    c_malformed_calc = _cand(
        "cand-2",
        2,
        query_type="CALCULATION",
        conf=0.85,
        signals={"math_match": True, "query_term_coverage": 0.8},
        sup={"has_calculator_output": "yes", "calculator_answer_confirmed": "yes"},
    )
    c_valid_calc = _cand(
        "cand-3",
        3,
        query_type="CALCULATION",
        conf=0.82,
        signals={"math_match": True, "query_term_coverage": 0.8},
        sup={"has_calculator_output": True, "calculator_answer_confirmed": True},
    )
    sel_calc.evaluate_candidate(c_missing_calc)
    sel_calc.evaluate_candidate(c_malformed_calc)
    sel_calc.evaluate_candidate(c_valid_calc)
    assert sel_calc.best is c_valid_calc

    # E83: Explicit math_match=False overrides calculator confirmation AND positive LLM PASS
    c_contradict = _cand(
        "cand-bad",
        1,
        query_type="CALCULATION",
        ver_status="passed",
        conf=0.85,
        signals={"math_match": False, "llm_verifier_completed": True, "llm_verifier_passed": True},
        sup={"has_calculator_output": True, "calculator_answer_confirmed": True},
    )
    bad_key = CandidateSelector(query_type="CALCULATION").comparison_key(c_contradict)
    assert bad_key[1] == 0  # math_confirmed overridden
    assert bad_key[2] == 0  # llm_verified_pass overridden

    # Missing & malformed retrieval flags cannot establish RAG grounding
    sel_rag = CandidateSelector(query_type="DOCUMENT_RETRIEVAL")
    c_missing_rag = _cand(
        "rag-1",
        1,
        query_type="DOCUMENT_RETRIEVAL",
        conf=0.85,
        signals={"evidence_overlap_ratio": 0.95, "top_retrieval_score": 0.95, "query_term_coverage": 0.7},
        sup={},  # has_retrieved_chunks omitted
    )
    c_malformed_rag = _cand(
        "rag-2",
        2,
        query_type="DOCUMENT_RETRIEVAL",
        conf=0.85,
        signals={"evidence_overlap_ratio": 0.95, "top_retrieval_score": 0.95, "query_term_coverage": 0.7},
        sup={"has_retrieved_chunks": 1},
    )
    c_valid_rag = _cand(
        "rag-3",
        3,
        query_type="DOCUMENT_RETRIEVAL",
        conf=0.80,
        signals={"evidence_overlap_ratio": 0.55, "top_retrieval_score": 0.75, "query_term_coverage": 0.7},
        sup={"has_retrieved_chunks": True},
    )
    sel_rag.evaluate_candidate(c_missing_rag)
    sel_rag.evaluate_candidate(c_malformed_rag)
    sel_rag.evaluate_candidate(c_valid_rag)
    assert sel_rag.best is c_valid_rag

    # Complex reasoning preserves legitimate mixed-tool evidence over single-tool
    sel_complex = CandidateSelector(query_type="COMPLEX_REASONING")
    c_llm_only = _cand(
        "cx-1",
        1,
        query_type="COMPLEX_REASONING",
        conf=0.85,
        signals={"llm_verifier_completed": True, "llm_verifier_passed": True, "query_term_coverage": 0.8},
        sup={"has_calculator_output": False, "has_retrieved_chunks": False},
    )
    c_mixed = _cand(
        "cx-2",
        2,
        query_type="COMPLEX_REASONING",
        conf=0.83,
        signals={
            "llm_verifier_completed": True,
            "llm_verifier_passed": True,
            "math_match": True,
            "evidence_overlap_ratio": 0.7,
            "top_retrieval_score": 0.8,
            "query_term_coverage": 0.8,
        },
        sup={"has_calculator_output": True, "has_retrieved_chunks": True},
    )
    sel_complex.evaluate_candidate(c_llm_only)
    sel_complex.evaluate_candidate(c_mixed)
    assert sel_complex.best is c_mixed

    # Simple query rejects unrelated unexecuted math & retrieval evidence (retains earlier attempt on tie)
    sel_simple = CandidateSelector(query_type="SIMPLE")
    s1 = _cand("s-1", 1, query_type="SIMPLE", conf=0.75, signals={"query_term_coverage": 0.8})
    s2 = _cand(
        "s-2",
        2,
        query_type="SIMPLE",
        conf=0.75,
        signals={
            "query_term_coverage": 0.8,
            "math_match": True,
            "evidence_overlap_ratio": 0.99,
            "top_retrieval_score": 0.99,
            "llm_verifier_passed": True,  # no llm_verifier_completed=True
        },
        sup={"has_calculator_output": False, "has_retrieved_chunks": True},
    )
    sel_simple.evaluate_candidate(s1)
    sel_simple.evaluate_candidate(s2)
    assert sel_simple.best is s1


def test_e84_e85_explanations_overflow_confidence_consistency_and_ties():
    # E84: Completeness-based selection gets accurate completeness explanation (not task evidence)
    sel_comp = CandidateSelector(query_type="COMPLEX_REASONING")
    c_low_cov = _cand(
        "c-1",
        1,
        query_type="COMPLEX_REASONING",
        conf=0.85,
        signals={"query_term_coverage": 0.50, "llm_verifier_completed": True, "llm_verifier_passed": True},
    )
    c_high_cov = _cand(
        "c-2",
        2,
        query_type="COMPLEX_REASONING",
        conf=0.78,
        signals={"query_term_coverage": 0.95, "llm_verifier_completed": True, "llm_verifier_passed": True},
    )
    sel_comp.evaluate_candidate(c_low_cov)
    sel_comp.evaluate_candidate(c_high_cov)
    assert sel_comp.best is c_high_cov
    trace_comp = sel_comp.finalize()
    rej_reason = trace_comp["candidates"][0]["selection_reason"].lower()
    assert "output completeness" in rej_reason
    assert "supporting evidence" not in rej_reason

    # E84: Malformed numeric confidence (NaN, inf, huge int, string) never crashes finalize/explain
    sel_bad_conf = CandidateSelector(query_type="SIMPLE")
    c_ok_conf = _cand("ok", 1, query_type="SIMPLE", conf=0.75, signals={"query_term_coverage": 0.8})
    for idx, bad_conf in enumerate((float("nan"), float("inf"), 10**400, "not-a-number"), start=2):
        c_bad = _cand(f"bad-{idx}", idx, query_type="SIMPLE", conf=0.80, signals={"query_term_coverage": 0.8})
        c_bad.assessment.confidence_score = bad_conf  # type: ignore[assignment]
        sel_bad_conf.evaluate_candidate(c_bad)
    sel_bad_conf.evaluate_candidate(c_ok_conf)
    trace_bad = sel_bad_conf.finalize()
    assert trace_bad["selected_candidate_id"] == "ok"
    assert math.isfinite(trace_bad["selected_confidence_score"])
    assert all(math.isfinite(entry["confidence_score"]) for entry in trace_bad["candidates"])

    # E85: Mismatched query_type metadata within one selector uses consistent policy & records mismatch
    sel_mismatch = CandidateSelector()
    m1 = _cand(
        "m-1",
        1,
        query_type="DOCUMENT_RETRIEVAL",
        conf=0.82,
        signals={"evidence_overlap_ratio": 0.70, "top_retrieval_score": 0.85, "query_term_coverage": 0.8},
        sup={"has_retrieved_chunks": True},
    )
    m2 = _cand(
        "m-2",
        2,
        query_type="CALCULATION",  # mismatched candidate metadata!
        conf=0.84,
        signals={"math_match": True, "evidence_overlap_ratio": 0.20, "top_retrieval_score": 0.30, "query_term_coverage": 0.8},
        sup={"has_calculator_output": True, "has_retrieved_chunks": True},
    )
    sel_mismatch.evaluate_candidate(m1)
    sel_mismatch.evaluate_candidate(m2)
    assert sel_mismatch.best is m1
    trace_mm = sel_mismatch.finalize()
    assert any("query_type_mismatch" in item for item in trace_mm["candidates"][1]["metadata_inconsistencies"])

    # Exact ties retain earlier candidate
    sel_tie = CandidateSelector(query_type="CALCULATION")
    t1 = _cand(
        "t-1",
        1,
        query_type="CALCULATION",
        conf=0.85,
        tier="fast_llm",
        signals={"math_match": True, "query_term_coverage": 0.85},
        sup={"has_calculator_output": True, "calculator_answer_confirmed": True},
    )
    t2 = _cand(
        "t-2",
        2,
        query_type="CALCULATION",
        conf=0.85,
        tier="advanced_llm",
        signals={"math_match": True, "query_term_coverage": 0.85},
        sup={"has_calculator_output": True, "calculator_answer_confirmed": True},
    )
    sel_tie.evaluate_candidate(t1)
    sel_tie.evaluate_candidate(t2)
    assert sel_tie.best is t1


