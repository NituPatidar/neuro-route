"""Evidence-based confidence estimation and defensive signal validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any


_OPERATIONAL_ISSUE_RE = re.compile(
    r"(?:\b(?:"
    r"time[d\s_-]*out|budget|insufficient\s+(?:time|budget)|skipped|unavailable|"
    r"credentials?|api[\s_-]*key|rate[\s_-]*limit|connection|network|"
    r"service\s+unavailable|503|429|provider\s+(?:error|failure|unavailable)|"
    r"malformed\s+(?:verifier|verdict|response)|empty\s+(?:verifier\s+)?response|"
    r"verifier\s+(?:error|timeout|timed\s+out|skipped|unavailable|failed\s+to\s+(?:run|complete)|returned\s+(?:empty|malformed|uncertain))"
    r")\b)",
    re.IGNORECASE,
)

_EXPLICIT_DEFECT_ISSUE_RE = re.compile(
    r"(?:\b(?:"
    r"incorrect|wrong|contradict\w*|mismatch|missing\s+(?:required|numeric|result)|"
    r"does\s+not\s+state|negates|too\s+brief|low\s+lexical\s+grounding|very\s+low\s+similarity|"
    r"candidate\s+answer\s+is\s+empty|llm-assisted\s+verifier\s+flagged|ungrounded|fabricat\w*|omits?"
    r")\b)",
    re.IGNORECASE,
)


def coerce_finite_float(
    value: Any,
    *,
    default: float | None = None,
    min_value: float | None = None,
    max_value: float | None = None,
) -> tuple[float | None, bool]:
    """Safely coerce a numeric signal to a bounded finite float.

    Returns (coerced_value, is_malformed).
    Missing/None returns (default, False). Booleans, non-numeric values,
    overflows (e.g. extremely large integers), NaN, infinities, and out-of-range
    values return (default, True) so malformed data never becomes strong evidence.
    """
    if value is None:
        return default, False
    if isinstance(value, bool):
        return default, True
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return default, True
    if not math.isfinite(num):
        return default, True
    if min_value is not None and num < min_value:
        return default, True
    if max_value is not None and num > max_value:
        return default, True
    return num, False


def coerce_unit_float(
    value: Any,
    *,
    default: float | None = None,
) -> tuple[float | None, bool]:
    """Validate a unit-interval numeric signal in [0.0, 1.0]."""
    return coerce_finite_float(value, default=default, min_value=0.0, max_value=1.0)


def coerce_optional_bool(value: Any) -> tuple[bool | None, bool]:
    """Validate an optional strict boolean signal without truthy-string coercion."""
    if value is None:
        return None, False
    if isinstance(value, bool):
        return value, False
    return None, True


def normalized_verifier_verdict(signals: dict[str, Any]) -> str | None:
    """Distinguish absent legacy metadata from a malformed explicit verdict."""
    if "llm_verifier_verdict" not in signals:
        return None
    raw = signals["llm_verifier_verdict"]
    verdict = raw.strip().upper() if isinstance(raw, str) else ""
    return verdict if verdict in {"PASS", "FAIL", "UNCERTAIN", "MALFORMED"} else "MALFORMED"


def diagnostic_json(value: Any, depth: int = 0) -> Any:
    """Copy bounded diagnostic values without sharing mutable internal state."""
    if depth >= 5:
        return None
    if isinstance(value, dict):
        return {key[:100]: diagnostic_json(item, depth + 1)
                for key, item in list(value.items())[:64] if isinstance(key, str)}
    if isinstance(value, (tuple, list)):
        return [diagnostic_json(item, depth + 1) for item in value[:32]]
    if isinstance(value, str):
        return value[:600]
    if type(value) is int:
        return value if value.bit_length() <= 64 else None
    if type(value) is float:
        return value if math.isfinite(value) else None
    return value if type(value) is bool else None


def _is_nonempty_flag(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return bool(value.strip())
    return False


def _classify_issues(
    issues: list[str],
    *,
    has_structured_op: bool,
    has_structured_defect: bool,
    llm_completed: bool | None,
) -> tuple[list[str], list[str]]:
    """Split preserved diagnostic issues into (answer_defect_issues, operational_issues)."""
    answer_defect_issues: list[str] = []
    operational_issues: list[str] = []

    for issue in issues:
        if _EXPLICIT_DEFECT_ISSUE_RE.search(issue):
            answer_defect_issues.append(issue)
        elif _OPERATIONAL_ISSUE_RE.search(issue):
            operational_issues.append(issue)
        elif has_structured_op and not has_structured_defect and llm_completed is not True:
            # Structured verifier signals show an operational failure with no defect indicator
            operational_issues.append(issue)
        else:
            answer_defect_issues.append(issue)

    return answer_defect_issues, operational_issues


@dataclass
class ConfidenceAssessment:
    confidence_score: float
    confidence_method: str
    verification_status: str
    should_escalate: bool
    explanation: str
    signals: dict[str, Any] = field(default_factory=dict)
    evidence_categories_used: list[str] = field(default_factory=list)
    verification_completeness: str = "unverified"
    verification_issues: list[str] = field(default_factory=list)
    confidence_limitations: list[str] = field(default_factory=list)
    assessment_reason_codes: list[str] = field(default_factory=list)
    has_answer_quality_defect: bool = False
    verification_unavailable: bool = False
    model_tier: str | None = None

    @property
    def score(self) -> float:
        return self.confidence_score

    @property
    def method(self) -> str:
        return self.confidence_method

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence_score": self.confidence_score,
            "confidence_method": self.confidence_method,
            "verification_status": self.verification_status,
            "should_escalate": self.should_escalate,
            "explanation": self.explanation,
            "signals": diagnostic_json(self.signals),
            "evidence_categories_used": list(self.evidence_categories_used),
            "verification_completeness": self.verification_completeness,
            "verification_issues": diagnostic_json(self.verification_issues),
            "confidence_limitations": list(self.confidence_limitations),
            "assessment_reason_codes": list(self.assessment_reason_codes),
            "has_answer_quality_defect": self.has_answer_quality_defect,
            "verification_unavailable": self.verification_unavailable,
            "model_tier": self.model_tier,
        }


class ConfidenceEvaluator:
    """Computes an interpretable, tier-agnostic uncalibrated heuristic confidence score.

    Task relevance rules:
      - CALCULATION (or calculator-only execution without an LLM tier):
          Uses deterministic numeric agreement (`math_match is True` or explicit
          `calculator_answer_confirmed` with a successfully executed calculator),
          output completeness, and optional completed LLM verification. Ignores
          unrelated RAG signals when retrieval did not run.
      - DOCUMENT_RETRIEVAL:
          Uses retrieved-document grounding (`rag_succeeded=True` with validated
          `evidence_overlap_ratio` / `top_retrieval_score`), output completeness,
          and optional completed LLM verification. Does not allow missing RAG or
          unrelated positive math signals to inflate confidence.
      - COMPLEX_REASONING / VERIFICATION_REQUIRED:
          Uses query coverage completeness baseline, mandatory LLM-assisted
          verification (only when completion is strictly established), and
          preserves legitimate mixed-tool evidence when `calculator_succeeded`
          or `rag_succeeded` is True.
      - SIMPLE / default:
          Uses tier-agnostic output completeness baseline and optional completed
          LLM verification; ignores unrelated numeric/retrieval signals when the
          corresponding tools did not execute.
    """

    def __init__(self, confidence_threshold: float = 0.65) -> None:
        self.confidence_threshold = confidence_threshold

    def evaluate(
        self,
        *,
        query_type: str,
        answer: str,
        verifier_metadata: dict[str, Any] | None,
        used_model_tier: str | None,
        calculator_succeeded: bool = False,
        calculator_answer_confirmed: bool = False,
        rag_succeeded: bool = False,
        calculation_required: bool = False,
        retrieval_required: bool = False,
        verification_required: bool = False,
    ) -> ConfidenceAssessment:
        if not (answer or "").strip():
            return ConfidenceAssessment(
                confidence_score=0.0,
                confidence_method="heuristic_empty_check",
                verification_status="failed",
                should_escalate=True,
                explanation="Uncalibrated heuristic confidence=0.00: No answer was produced.",
                signals={"non_empty": False},
                evidence_categories_used=[],
                verification_completeness="failed",
                verification_issues=["No answer was produced."],
                confidence_limitations=["uncalibrated_heuristic", "empty_candidate_answer"],
                assessment_reason_codes=["demonstrated_incorrectness"],
                has_answer_quality_defect=True,
                verification_unavailable=False,
                model_tier=used_model_tier,
            )

        meta = verifier_metadata if isinstance(verifier_metadata, dict) else {}
        raw_signals_obj = meta.get("signals")
        signals_input: dict[str, Any] = dict(raw_signals_obj) if isinstance(raw_signals_obj, dict) else {}
        normalized_signals: dict[str, Any] = dict(signals_input)

        raw_issues = meta.get("issues")
        issues = (
            [str(item) for item in raw_issues if str(item).strip()]
            if isinstance(raw_issues, (list, tuple))
            else []
        )
        raw_status = str(meta.get("verification_status") or "unverified").strip().lower()
        if raw_status not in {"passed", "partial", "unverified", "failed"}:
            raw_status = "unverified"
        verification_status = raw_status

        evidence_categories: list[str] = []
        limitations: list[str] = ["uncalibrated_heuristic"]
        reason_codes: list[str] = []
        score_parts: list[float] = []
        notes: list[str] = []

        # 1. Defensive validation & normalization of numeric/boolean signals
        raw_cov, cov_malformed = coerce_unit_float(signals_input.get("query_term_coverage"), default=None)
        if cov_malformed:
            limitations.append("malformed_signal:query_term_coverage")
            normalized_signals["query_term_coverage"] = None
            effective_coverage = 0.0
        elif raw_cov is None:
            limitations.append("query_term_coverage_missing")
            effective_coverage = 0.5
        else:
            normalized_signals["query_term_coverage"] = raw_cov
            effective_coverage = raw_cov
            evidence_categories.append("output_completeness")

        math_match, math_malformed = (
            coerce_optional_bool(signals_input.get("math_match"))
            if "math_match" in signals_input
            else (None, False)
        )
        if math_malformed:
            limitations.append("malformed_signal:math_match")
            normalized_signals["math_match"] = None
        elif "math_match" in signals_input:
            normalized_signals["math_match"] = math_match

        overlap, overlap_malformed = (
            coerce_unit_float(signals_input.get("evidence_overlap_ratio"), default=None)
            if "evidence_overlap_ratio" in signals_input
            else (None, False)
        )
        if overlap_malformed:
            limitations.append("malformed_signal:evidence_overlap_ratio")
            normalized_signals["evidence_overlap_ratio"] = None
        elif "evidence_overlap_ratio" in signals_input:
            normalized_signals["evidence_overlap_ratio"] = overlap

        top_sim, top_sim_malformed = (
            coerce_unit_float(signals_input.get("top_retrieval_score"), default=None)
            if "top_retrieval_score" in signals_input
            else (None, False)
        )
        if top_sim_malformed:
            limitations.append("malformed_signal:top_retrieval_score")
            normalized_signals["top_retrieval_score"] = None
        elif "top_retrieval_score" in signals_input:
            normalized_signals["top_retrieval_score"] = top_sim

        llm_requested, llm_req_malformed = (
            coerce_optional_bool(signals_input.get("llm_verifier_requested"))
            if "llm_verifier_requested" in signals_input
            else (None, False)
        )
        if llm_req_malformed:
            limitations.append("malformed_signal:llm_verifier_requested")
            normalized_signals["llm_verifier_requested"] = None

        llm_completed, llm_completed_malformed = (
            coerce_optional_bool(signals_input.get("llm_verifier_completed"))
            if "llm_verifier_completed" in signals_input
            else (None, False)
        )
        if llm_completed_malformed:
            limitations.append("malformed_signal:llm_verifier_completed")
            normalized_signals["llm_verifier_completed"] = None

        llm_passed, llm_passed_malformed = (
            coerce_optional_bool(signals_input.get("llm_verifier_passed"))
            if "llm_verifier_passed" in signals_input
            else (None, False)
        )
        if llm_passed_malformed:
            limitations.append("malformed_signal:llm_verifier_passed")
            normalized_signals["llm_verifier_passed"] = None

        llm_inconclusive, llm_inconc_malformed = (
            coerce_optional_bool(signals_input.get("llm_verifier_inconclusive"))
            if "llm_verifier_inconclusive" in signals_input
            else (None, False)
        )
        if llm_inconc_malformed:
            normalized_signals["llm_verifier_inconclusive"] = None

        llm_malformed_flag, llm_malf_flag_malformed = (
            coerce_optional_bool(signals_input.get("llm_verifier_malformed"))
            if "llm_verifier_malformed" in signals_input
            else (None, False)
        )
        if llm_malf_flag_malformed:
            normalized_signals["llm_verifier_malformed"] = None

        verdict = normalized_verifier_verdict(signals_input)
        if verdict is not None:
            normalized_signals["llm_verifier_verdict"] = verdict

        has_verifier_skip = _is_nonempty_flag(signals_input.get("llm_verifier_skipped"))
        has_verifier_error = (
            _is_nonempty_flag(signals_input.get("llm_verifier_error"))
            or _is_nonempty_flag(signals_input.get("llm_verifier_error_code"))
        )
        verifier_malformed_output = bool(llm_malformed_flag is True or verdict == "MALFORMED")
        verifier_inconclusive_output = bool(llm_inconclusive is True or verdict == "UNCERTAIN")

        llm_indicated = bool(
            llm_requested is True
            or "llm_verifier_completed" in signals_input
            or "llm_verifier_passed" in signals_input
            or verdict is not None
            or llm_inconclusive is True
            or llm_malformed_flag is True
            or has_verifier_skip
            or has_verifier_error
        )

        # Completion is established ONLY when strict boolean True is present without contradicting failure/skip flags
        llm_completion_established = bool(
            llm_completed is True
            and not has_verifier_skip
            and not has_verifier_error
            and not verifier_inconclusive_output
            and not verifier_malformed_output
            and (verdict is not None or llm_passed is not None)
        )

        if llm_indicated and not llm_completion_established:
            if llm_completed is False:
                limitations.append("llm_verifier_explicitly_incomplete")
                if llm_passed is True or verdict == "PASS":
                    limitations.append("contradictory_llm_verifier_metadata")
            elif llm_completed_malformed:
                limitations.append("llm_verifier_completion_unestablished")
            elif llm_completed is None:
                limitations.append("llm_verifier_completion_missing")
            elif llm_completed is True and (
                has_verifier_skip or has_verifier_error or verifier_inconclusive_output or verifier_malformed_output
            ):
                limitations.append("contradictory_llm_verifier_metadata")
                normalized_signals["llm_verifier_completed"] = False

            # Never propagate incomplete/unestablished positive LLM approval downstream
            if "llm_verifier_passed" in normalized_signals and llm_passed is True:
                normalized_signals["llm_verifier_passed"] = None
            if "llm_verifier_passed" in normalized_signals and llm_passed is False:
                normalized_signals["llm_verifier_passed"] = None
        elif llm_completion_established and verdict in {"PASS", "FAIL"}:
            if verdict == "FAIL":
                if llm_passed is True:
                    limitations.append("contradictory_llm_verifier_metadata")
                llm_passed = False
                normalized_signals["llm_verifier_passed"] = False

        # Base completeness contribution (strictly tier-agnostic)
        score_parts.append(0.45 + 0.35 * effective_coverage)

        # 2. Determine task category strictly from query_type (or calculator-only execution)
        is_calc_task = query_type == "CALCULATION"
        is_rag_task = query_type == "DOCUMENT_RETRIEVAL"
        is_complex_or_verif = query_type in {"COMPLEX_REASONING", "VERIFICATION_REQUIRED"}

        # Detect stray unrelated signals when corresponding tools did not run
        unrelated_math_signal = bool(
            math_match is True and not calculator_succeeded
        )
        if unrelated_math_signal:
            limitations.append("ignored_unrelated_numeric_signal")
            normalized_signals["math_match"] = None
            math_match_for_scoring: bool | None = None
        else:
            math_match_for_scoring = math_match

        unrelated_rag_signals = bool(
            not rag_succeeded and (overlap is not None or top_sim is not None)
        )
        if unrelated_rag_signals and not is_rag_task:
            limitations.append("ignored_unrelated_retrieval_signals")
        if not rag_succeeded:
            if "evidence_overlap_ratio" in normalized_signals:
                normalized_signals["evidence_overlap_ratio"] = None
            if "top_retrieval_score" in normalized_signals:
                normalized_signals["top_retrieval_score"] = None

        # Pre-check completed LLM fail & answer issues so calculator confirmation never masks failures
        completed_llm_fail = bool(
            llm_completion_established and (llm_passed is False or verdict == "FAIL")
        )
        structured_op_pre = bool(
            has_verifier_skip
            or has_verifier_error
            or verifier_malformed_output
            or verifier_inconclusive_output
            or (verification_required and not meta)
        )
        rag_low_grounding = bool(
            rag_succeeded
            and (is_rag_task or is_complex_or_verif or retrieval_required)
            and ((overlap is not None and overlap < 0.15) or (top_sim is not None and top_sim < 0.05))
        )
        structured_defect_pre = bool(
            math_match is False
            or completed_llm_fail
            or signals_input.get("non_empty") is False
            or rag_low_grounding
        )
        answer_defect_issues, operational_issues = _classify_issues(
            issues,
            has_structured_op=structured_op_pre,
            has_structured_defect=structured_defect_pre,
            llm_completed=llm_completed,
        )

        verification_unavailable = bool(
            has_verifier_skip
            or has_verifier_error
            or verifier_malformed_output
            or bool(operational_issues)
            or (verification_required and not meta)
        )
        if verification_unavailable:
            evidence_categories.append("verification_availability")
            limitations.append("verification_infrastructure_unavailable_or_skipped")

        # 3. Task-aware primary evidence evaluation (never biased by fast_llm vs advanced_llm)
        deterministic_confirmed = False

        if is_calc_task:
            if math_match_for_scoring is True:
                deterministic_confirmed = True
                evidence_categories.append("deterministic_numeric_agreement")
                score_parts.append(0.95)
                notes.append("answer matches deterministic calculator output")
                method = "heuristic_math_validation"
            elif math_match_for_scoring is False:
                evidence_categories.append("deterministic_numeric_agreement")
                score_parts.append(0.25)
                notes.append("answer diverges from deterministic calculator output")
                method = "heuristic_math_validation"
                verification_status = "failed"
                if calculator_answer_confirmed or llm_passed is True:
                    limitations.append("numeric_disagreement_overrides_other_approvals")
            elif (
                calculator_succeeded
                and calculator_answer_confirmed
                and verification_status in {"passed", "unverified"}
                and not answer_defect_issues
                and not completed_llm_fail
            ):
                deterministic_confirmed = True
                evidence_categories.append("deterministic_numeric_agreement")
                score_parts.append(0.95)
                notes.append("answer confirmed as deterministic calculation result")
                method = "heuristic_deterministic_tool"
                verification_status = "passed"
            elif calculator_succeeded and used_model_tier is None:
                # Calculator ran without LLM, but answer confirmation is missing or upstream failed/partial
                score_parts.append(0.40)
                notes.append("calculator executed, but answer could not be confirmed as verified")
                method = "heuristic_deterministic_tool"
                limitations.append("calculator_output_not_confirmed")
                reason_codes.append("insufficient_supporting_evidence")
            elif calculator_succeeded:
                score_parts.append(0.45)
                notes.append("calculator executed, but numeric agreement in answer was not verified")
                method = "heuristic_math_unverified"
                limitations.append("calculator_agreement_not_verified")
                reason_codes.append("insufficient_supporting_evidence")
            else:
                score_parts.append(0.45)
                notes.append("calculation query lacked confirmed deterministic tool verification")
                method = "heuristic_math_unverified"
                limitations.append("missing_deterministic_calculation_evidence")
                reason_codes.append("insufficient_supporting_evidence")

        elif is_rag_task:
            if rag_succeeded and overlap is not None:
                evidence_categories.append("retrieved_document_grounding")
                eff_top_sim = top_sim if top_sim is not None else 0.0
                rag_score = min(0.96, 0.40 + 0.35 * min(1.0, overlap * 2.0) + 0.25 * eff_top_sim)
                score_parts.append(rag_score)
                notes.append(f"RAG evidence overlap={overlap:.2f}, top_similarity={eff_top_sim:.2f}")
                limitations.append("lexical_grounding_does_not_prove_factual_correctness")
                method = "heuristic_retrieval_support_and_verification"
                if overlap < 0.15 or eff_top_sim < 0.05:
                    reason_codes.append("insufficient_supporting_evidence")
            else:
                score_parts.append(0.35 if not rag_succeeded else 0.40)
                notes.append("document retrieval evidence missing or unverified")
                limitations.append("missing_retrieval_evidence")
                reason_codes.append("insufficient_supporting_evidence")
                method = "heuristic_retrieval_missing_evidence"

        else:
            # SIMPLE, COMPLEX_REASONING, VERIFICATION_REQUIRED: tier-agnostic baseline + valid mixed tools
            neutral_completeness = 0.72 if query_type == "SIMPLE" else 0.68
            score_parts.append(neutral_completeness)
            notes.append(
                "tier-agnostic heuristic based on query coverage and output completeness "
                "(external factual ground truth not verified)"
            )
            limitations.append("external_factual_ground_truth_not_verified")
            method = "heuristic_output_completeness"

            if math_match_for_scoring is False:
                evidence_categories.append("deterministic_numeric_agreement")
                score_parts.append(0.25)
                notes.append("answer diverges from deterministic calculator output")
                verification_status = "failed"
                method = f"{method}_with_math_check"
            elif is_complex_or_verif and calculator_succeeded:
                if math_match_for_scoring is True or (
                    calculator_answer_confirmed
                    and verification_status in {"passed", "unverified"}
                    and not answer_defect_issues
                    and not completed_llm_fail
                ):
                    evidence_categories.append("deterministic_numeric_agreement")
                    score_parts.append(0.95)
                    notes.append("answer matches deterministic calculator output")
                    method = f"{method}_with_math_check"

            if is_complex_or_verif and rag_succeeded and overlap is not None:
                evidence_categories.append("retrieved_document_grounding")
                eff_top_sim = top_sim if top_sim is not None else 0.0
                rag_score = min(0.96, 0.40 + 0.35 * min(1.0, overlap * 2.0) + 0.25 * eff_top_sim)
                score_parts.append(rag_score)
                notes.append(f"RAG evidence overlap={overlap:.2f}, top_similarity={eff_top_sim:.2f}")
                limitations.append("lexical_grounding_does_not_prove_factual_correctness")
                if overlap < 0.15 or eff_top_sim < 0.05:
                    reason_codes.append("insufficient_supporting_evidence")

        # 4. LLM-assisted verification signal (strict completion required for PASS; secondary to math failure)
        if llm_completion_established:
            if llm_passed is True:
                evidence_categories.append("llm_assisted_verification")
                if math_match is not False:
                    score_parts.append(0.86)
                    notes.append("completed LLM-assisted verifier passed")
                else:
                    notes.append("LLM-assisted verifier passed, but deterministic math check failed")
                limitations.append("llm_assisted_verification_not_independent_proof")
                method = f"{method}_with_llm_check"
            elif llm_passed is False or verdict == "FAIL":
                evidence_categories.append("llm_assisted_verification")
                score_parts.append(0.30)
                notes.append("completed LLM-assisted verifier flagged issues")
                verification_status = "failed"
                method = f"{method}_with_llm_check"
            else:
                limitations.append("llm_verifier_verdict_missing_or_malformed")
        elif llm_indicated:
            notes.append("LLM-assisted verification did not establish completion")

        # 5. Enforce consistency between verification_status, completeness, and defects (E74-E77)
        has_answer_quality_defect = bool(
            math_match is False
            or completed_llm_fail
            or bool(answer_defect_issues)
            or rag_low_grounding
            or (verification_status == "failed" and not verification_unavailable)
        )

        if has_answer_quality_defect:
            verification_status = "failed"
        elif verification_status == "failed" and verification_unavailable:
            # Operational verification failure without answer defects must not masquerade as answer failure
            verification_status = "partial"

        # Determine whether required/requested verification completed honestly
        calc_verification_satisfied = bool(is_calc_task and deterministic_confirmed)
        llm_required_or_requested = bool(is_complex_or_verif or llm_indicated)

        if verification_status == "passed":
            if (is_calc_task or calculation_required) and not (
                calc_verification_satisfied or (calculator_succeeded and math_match_for_scoring is True)
            ):
                verification_status = "partial"
                notes.append("numeric agreement was not confirmed; treating generic passed status as partial")
            elif (is_rag_task or retrieval_required) and not (
                rag_succeeded and overlap is not None and not rag_low_grounding
            ) and (retrieval_required or verification_required or not rag_succeeded):
                verification_status = "partial"
                notes.append("retrieval grounding evidence missing; treating generic passed status as partial")
            elif llm_required_or_requested and not llm_completion_established and not calc_verification_satisfied:
                verification_status = "partial"
                notes.append("LLM-assisted verification did not complete; treating status as partial")
            elif verification_required and verification_unavailable and not calc_verification_satisfied:
                verification_status = "partial"
                notes.append("required verification was unavailable; treating status as partial")

        raw_score = sum(score_parts) / len(score_parts)

        # Enforce hard verification status penalties & caps
        if verification_status == "failed":
            raw_score = min(raw_score, 0.45)
        elif verification_status == "partial":
            notes.append("verification or numerical conclusion incomplete (partial verification)")
            limitations.append("incomplete_verification_check")
            raw_score = min(raw_score, max(0.0, self.confidence_threshold - 0.05))
        elif verification_required and verification_status == "unverified":
            notes.append("mandatory verification step did not complete")
            limitations.append("mandatory_verification_unverified")
            raw_score = min(raw_score, max(0.0, self.confidence_threshold - 0.05))

        if has_answer_quality_defect:
            reason_codes.append("demonstrated_incorrectness")
        if verification_unavailable:
            reason_codes.append("operational_verification_failure")
        if verification_status in {"partial", "unverified"}:
            reason_codes.append("incomplete_verification")
        if (
            verification_status == "passed"
            and not has_answer_quality_defect
            and not verification_unavailable
            and not (llm_indicated and not llm_completion_established and not calc_verification_satisfied)
        ):
            reason_codes.append("successful_heuristic_verification")

        if verification_status == "failed":
            verification_completeness = "failed"
        elif verification_unavailable and not meta:
            verification_completeness = "unavailable"
        elif verification_status == "passed" and not verification_unavailable:
            verification_completeness = "complete"
        elif verification_status == "partial":
            verification_completeness = "partial"
        elif verification_unavailable:
            verification_completeness = "unavailable"
        else:
            verification_completeness = "unverified"

        mandatory_incomplete = verification_required and verification_status in {"partial", "unverified"}
        if mandatory_incomplete:
            notes.append("escalation recommended due to incomplete mandatory verification")

        if not math.isfinite(raw_score):
            raw_score = 0.0
        confidence_score = max(0.0, min(0.99, raw_score))
        should_escalate = (
            verification_status == "failed"
            or mandatory_incomplete
            or confidence_score < self.confidence_threshold
        )

        # Deduplicate preserving order
        dedup_categories = list(dict.fromkeys(evidence_categories))
        dedup_limitations = list(dict.fromkeys(limitations))
        dedup_reason_codes = list(dict.fromkeys(reason_codes))

        explanation = (
            f"Uncalibrated heuristic confidence={confidence_score:.2f} ({query_type}): "
            + "; ".join(notes)
            + (f". Issues: {'; '.join(issues)}" if issues else ".")
        )
        return ConfidenceAssessment(
            confidence_score=confidence_score,
            confidence_method=method,
            verification_status=verification_status,
            should_escalate=should_escalate,
            explanation=explanation,
            signals=normalized_signals,
            evidence_categories_used=dedup_categories,
            verification_completeness=verification_completeness,
            verification_issues=issues,
            confidence_limitations=dedup_limitations,
            assessment_reason_codes=dedup_reason_codes,
            has_answer_quality_defect=has_answer_quality_defect,
            verification_unavailable=verification_unavailable,
            model_tier=used_model_tier,
        )
