"""Task-aware, quality-aware candidate selection and selection explainability."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.core.confidence import (
    ConfidenceAssessment,
    coerce_optional_bool,
    coerce_unit_float,
    diagnostic_json,
    normalized_verifier_verdict,
)

_VERIFICATION_RANK: dict[str, int] = {
    "passed": 4,
    "partial": 3,
    "unverified": 2,
    "failed": 1,
}

_VALID_QUERY_TYPES: frozenset[str] = frozenset(
    {
        "SIMPLE",
        "CALCULATION",
        "DOCUMENT_RETRIEVAL",
        "COMPLEX_REASONING",
        "VERIFICATION_REQUIRED",
    }
)


def _is_nonempty_flag(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return bool(value.strip())
    return False


def _normalize_status(raw_status: Any) -> tuple[str, bool]:
    """Normalize verification status; unknown/malformed values default to 'unverified'."""
    if not isinstance(raw_status, str):
        return "unverified", True
    cleaned = raw_status.strip().lower()
    if cleaned in _VERIFICATION_RANK:
        return cleaned, False
    return "unverified", True


def _normalize_query_type(raw_query_type: Any) -> tuple[str, bool]:
    """Normalize query_type to a known policy category without crashing."""
    if not isinstance(raw_query_type, str):
        return "SIMPLE", True
    cleaned = raw_query_type.strip().upper()
    if cleaned in _VALID_QUERY_TYPES:
        return cleaned, False
    return "SIMPLE", True


@dataclass
class ExecutionCandidate:
    """Represents a single orchestration attempt's answer and coupled assessment."""

    candidate_id: str
    attempt_number: int
    attempt_kind: str
    answer: str
    assessment: ConfidenceAssessment
    model_tier: str | None
    verification_status: str
    usable: bool = True
    supporting_evidence: dict[str, Any] = field(default_factory=dict)
    query_type: str = "SIMPLE"


class CandidateSelector:
    """Compares execution candidates deterministically using a single request-level policy.

    Comparison Policy (fixed 8-element canonical tuple across all categories):
      Index 0       : Authoritative verification status rank
                      (passed=4 > partial=3 > unverified=2 > failed=1).
      Indices 1..4  : Task-appropriate validated supporting evidence (strictly gated on
                      validated tool execution / verifier completion signals):
                      - CALCULATION: (math_confirmed, llm_verified_pass, 0.0, 0.0)
                      - DOCUMENT_RETRIEVAL: (has_meaningful_rag, overlap, top_sim, llm_verified_pass)
                      - COMPLEX_REASONING / VERIFICATION_REQUIRED:
                          (llm_verified_pass, math_confirmed, has_meaningful_rag, overlap)
                      - SIMPLE / default:
                          (llm_verified_pass, math_confirmed, 0.0, 0.0)
      Index 5 (-3)  : Output completeness (`query_term_coverage`).
      Index 6 (-2)  : Validated heuristic confidence score.
      Index 7 (-1)  : Stable tie-breaker (`-attempt_number`, preferring earlier attempts).
    """

    SELECTION_POLICY = (
        "verification_status > task_aware_evidence > output_completeness > heuristic_confidence > earlier_attempt"
    )

    def __init__(self, query_type: str | None = None) -> None:
        self._candidates: list[ExecutionCandidate] = []
        self._best: ExecutionCandidate | None = None
        self._inconsistencies_by_index: list[list[str]] = []
        if query_type is not None:
            norm_qt, _ = _normalize_query_type(query_type)
            self._policy_query_type: str | None = norm_qt
        else:
            self._policy_query_type = None

    @property
    def best(self) -> ExecutionCandidate | None:
        return self._best

    def _effective_usable(self, candidate: ExecutionCandidate) -> bool:
        """A candidate is usable only if its usability flag is strict True and answer is non-whitespace."""
        usable_flag, malformed = coerce_optional_bool(candidate.usable)
        if malformed or usable_flag is not True:
            return False
        return isinstance(candidate.answer, str) and bool(candidate.answer.strip())

    def _resolve_verification_status(self, candidate: ExecutionCandidate) -> tuple[str, list[str]]:
        """Use the coupled ConfidenceAssessment as authoritative status without ever upgrading."""
        inconsistencies: list[str] = []
        raw_assess_status = getattr(candidate.assessment, "verification_status", None)
        assess_status, assess_malformed = _normalize_status(raw_assess_status)
        if assess_malformed:
            inconsistencies.append(f"malformed_assessment_verification_status:{raw_assess_status!r}")

        cand_status, cand_malformed = _normalize_status(candidate.verification_status)
        if cand_malformed:
            inconsistencies.append(f"malformed_candidate_verification_status:{candidate.verification_status!r}")
        elif cand_status != assess_status:
            inconsistencies.append(
                f"verification_status_mismatch:candidate={cand_status},assessment={assess_status}"
            )

        return assess_status, inconsistencies

    def _validated_signals(
        self,
        candidate: ExecutionCandidate,
        *,
        auth_status: str,
    ) -> tuple[dict[str, Any], list[str]]:
        inconsistencies: list[str] = []
        raw_sigs = getattr(candidate.assessment, "signals", None)
        sigs = dict(raw_sigs) if isinstance(raw_sigs, dict) else {}
        raw_sup = getattr(candidate, "supporting_evidence", None)
        sup = dict(raw_sup) if isinstance(raw_sup, dict) else {}

        # 1. Strict tool execution & numeric validation
        has_calc_exec, calc_flag_malformed = (
            coerce_optional_bool(sup.get("has_calculator_output"))
            if "has_calculator_output" in sup
            else (None, False)
        )
        if calc_flag_malformed:
            inconsistencies.append("malformed_flag:has_calculator_output")

        calc_confirmed_flag, calc_conf_malformed = (
            coerce_optional_bool(sup.get("calculator_answer_confirmed"))
            if "calculator_answer_confirmed" in sup
            else (None, False)
        )
        if calc_conf_malformed:
            inconsistencies.append("malformed_flag:calculator_answer_confirmed")

        raw_math_match, math_malformed = (
            coerce_optional_bool(sigs.get("math_match"))
            if "math_match" in sigs
            else (None, False)
        )
        if math_malformed:
            inconsistencies.append("malformed_signal:math_match")

        if raw_math_match is False and calc_confirmed_flag is True:
            inconsistencies.append("contradictory_calculator_confirmation:math_match=False")

        # Positive calculator agreement requires strict calculator execution and no numeric disagreement
        if has_calc_exec is True and raw_math_match is not False and sigs.get("math_conclusion_ambiguous") is not True:
            math_confirmed = (
                1
                if (
                    raw_math_match is True
                    or (auth_status == "passed" and calc_confirmed_flag is True)
                )
                else 0
            )
        else:
            math_confirmed = 0

        # 2. Strict LLM verifier completion + passing verdict validation
        raw_llm_passed, llm_passed_malformed = (
            coerce_optional_bool(sigs.get("llm_verifier_passed"))
            if "llm_verifier_passed" in sigs
            else (None, False)
        )
        if llm_passed_malformed:
            inconsistencies.append("malformed_signal:llm_verifier_passed")

        raw_llm_completed, llm_completed_malformed = (
            coerce_optional_bool(sigs.get("llm_verifier_completed"))
            if "llm_verifier_completed" in sigs
            else (None, False)
        )
        if llm_completed_malformed:
            inconsistencies.append("malformed_signal:llm_verifier_completed")

        raw_llm_inconclusive, _ = coerce_optional_bool(sigs.get("llm_verifier_inconclusive"))
        raw_llm_malformed, _ = coerce_optional_bool(sigs.get("llm_verifier_malformed"))
        verdict = normalized_verifier_verdict(sigs)
        has_skip = _is_nonempty_flag(sigs.get("llm_verifier_skipped"))
        has_error = _is_nonempty_flag(sigs.get("llm_verifier_error")) or _is_nonempty_flag(
            sigs.get("llm_verifier_error_code")
        )

        llm_completion_ok = bool(
            raw_llm_completed is True
            and not llm_completed_malformed
            and not llm_passed_malformed
            and not has_skip
            and not has_error
            and raw_llm_inconclusive is not True
            and raw_llm_malformed is not True
            and verdict not in {"UNCERTAIN", "MALFORMED", "FAIL"}
        )
        if raw_llm_passed is True and not llm_completion_ok:
            inconsistencies.append("incomplete_or_contradictory_llm_verifier_pass")

        # Numeric disagreement overrides positive LLM approval
        if raw_math_match is False:
            llm_verified_pass = 0
        else:
            llm_verified_pass = 1 if (llm_completion_ok and raw_llm_passed is True) else 0

        # 3. Strict retrieved-document execution & overlap validation
        has_rag_exec, rag_flag_malformed = (
            coerce_optional_bool(sup.get("has_retrieved_chunks"))
            if "has_retrieved_chunks" in sup
            else (None, False)
        )
        if rag_flag_malformed:
            inconsistencies.append("malformed_flag:has_retrieved_chunks")

        if has_rag_exec is True:
            overlap_val, overlap_malf = coerce_unit_float(sigs.get("evidence_overlap_ratio"), default=0.0)
            top_sim_val, sim_malf = coerce_unit_float(sigs.get("top_retrieval_score"), default=0.0)
            if overlap_malf:
                inconsistencies.append("malformed_signal:evidence_overlap_ratio")
            if sim_malf:
                inconsistencies.append("malformed_signal:top_retrieval_score")
            overlap = float(overlap_val or 0.0)
            top_sim = float(top_sim_val or 0.0)
            has_meaningful_rag = (
                1
                if (overlap >= 0.15 and (top_sim >= 0.05 or "top_retrieval_score" not in sigs))
                else 0
            )
        else:
            overlap = 0.0
            top_sim = 0.0
            has_meaningful_rag = 0

        # 4. Completeness & validated confidence
        coverage_val, cov_malf = coerce_unit_float(sigs.get("query_term_coverage"), default=0.0)
        if cov_malf:
            inconsistencies.append("malformed_signal:query_term_coverage")
        coverage = float(coverage_val or 0.0)

        raw_conf = getattr(candidate.assessment, "confidence_score", 0.0)
        conf_val, conf_malf = coerce_unit_float(raw_conf, default=0.0)
        if conf_malf:
            inconsistencies.append("malformed_signal:confidence_score")
        conf = float(conf_val or 0.0)

        return (
            {
                "math_confirmed": math_confirmed,
                "llm_verified_pass": llm_verified_pass,
                "has_meaningful_rag": has_meaningful_rag,
                "overlap": overlap,
                "top_sim": top_sim,
                "coverage": coverage,
                "conf": conf,
            },
            inconsistencies,
        )

    def _effective_policy_query_type(self, candidate: ExecutionCandidate) -> str:
        if self._policy_query_type is not None:
            return self._policy_query_type
        norm_qt, _ = _normalize_query_type(candidate.query_type)
        return norm_qt

    def comparison_key(
        self,
        candidate: ExecutionCandidate,
        *,
        policy_query_type: str | None = None,
    ) -> tuple[Any, ...]:
        """Compute deterministic fixed-length comparison tuple for a candidate under one policy."""
        auth_status, _ = self._resolve_verification_status(candidate)
        ver_rank = _VERIFICATION_RANK.get(auth_status, 0)
        v, _ = self._validated_signals(candidate, auth_status=auth_status)

        if policy_query_type is not None:
            qtype, _ = _normalize_query_type(policy_query_type)
        else:
            qtype = self._effective_policy_query_type(candidate)

        attempt_num = candidate.attempt_number if isinstance(candidate.attempt_number, int) else 0
        requirements = candidate.supporting_evidence if isinstance(candidate.supporting_evidence, dict) else {}
        if requirements.get("calculation_required") is True and requirements.get("retrieval_required") is True:
            return (ver_rank, min(v["math_confirmed"], v["has_meaningful_rag"]), v["math_confirmed"],
                    v["overlap"], v["llm_verified_pass"], v["coverage"], v["conf"], -attempt_num)

        if qtype == "CALCULATION":
            # Deterministic numeric confirmation outranks LLM-only approval; RAG ignored.
            return (
                ver_rank,
                v["math_confirmed"],
                v["llm_verified_pass"],
                0.0,
                0.0,
                v["coverage"],
                v["conf"],
                -attempt_num,
            )

        if qtype == "DOCUMENT_RETRIEVAL":
            # Meaningful RAG grounding prioritizes retrieval tasks; numeric signals ignored.
            return (
                ver_rank,
                v["has_meaningful_rag"],
                v["overlap"],
                v["top_sim"],
                v["llm_verified_pass"],
                v["coverage"],
                v["conf"],
                -attempt_num,
            )

        if qtype in {"COMPLEX_REASONING", "VERIFICATION_REQUIRED"}:
            # Preserves completed LLM verification alongside valid mixed-tool evidence.
            return (
                ver_rank,
                v["llm_verified_pass"],
                v["math_confirmed"],
                v["has_meaningful_rag"],
                v["overlap"],
                v["coverage"],
                v["conf"],
                -attempt_num,
            )

        # SIMPLE / default: preserves slot [2] for math_confirmed when calc legitimately ran; ignores RAG.
        return (
            ver_rank,
            v["llm_verified_pass"],
            v["math_confirmed"],
            0.0,
            0.0,
            v["coverage"],
            v["conf"],
            -attempt_num,
        )

    def _explain_comparison(self, winner: ExecutionCandidate, loser: ExecutionCandidate) -> str:
        policy_qt = self._policy_query_type or _normalize_query_type(winner.query_type)[0]
        w_status, _ = self._resolve_verification_status(winner)
        l_status, _ = self._resolve_verification_status(loser)
        w_key = self.comparison_key(winner, policy_query_type=policy_qt)
        l_key = self.comparison_key(loser, policy_query_type=policy_qt)

        if w_key[0] != l_key[0]:
            return f"higher verification status ('{w_status}' > '{l_status}')"
        if w_key[1:-3] != l_key[1:-3]:
            return (
                f"stronger task-appropriate supporting evidence for {policy_qt} "
                f"at equivalent verification status ('{w_status}')"
            )
        if w_key[-3] != l_key[-3]:
            return (
                f"higher output completeness ({w_key[-3]:.3f} > {l_key[-3]:.3f}) "
                f"at equivalent verification status ('{w_status}')"
            )
        if w_key[-2] != l_key[-2]:
            return (
                f"higher heuristic confidence ({w_key[-2]:.3f} > {l_key[-2]:.3f}) "
                f"at equivalent verification status ('{w_status}')"
            )
        return "earlier attempt retained under stable tie-breaking policy"

    def evaluate_candidate(self, candidate: ExecutionCandidate) -> ExecutionCandidate | None:
        """Normalize metadata, record the candidate, and update the selected best candidate."""
        cand_qt, qt_malformed = _normalize_query_type(candidate.query_type)
        if self._policy_query_type is None:
            self._policy_query_type = cand_qt

        effective_usable = self._effective_usable(candidate)
        auth_status, status_inconsistencies = self._resolve_verification_status(candidate)
        _, signal_inconsistencies = self._validated_signals(candidate, auth_status=auth_status)

        inconsistencies = list(status_inconsistencies) + list(signal_inconsistencies)
        if qt_malformed:
            inconsistencies.append(f"malformed_query_type:{candidate.query_type!r}")
        elif cand_qt != self._policy_query_type:
            inconsistencies.append(
                f"query_type_mismatch:candidate={cand_qt},selector_policy={self._policy_query_type}"
            )
        if candidate.usable is True and not effective_usable:
            inconsistencies.append("unusable_empty_or_whitespace_answer")

        # Keep candidate fields consistent with authoritative evaluation
        candidate.verification_status = auth_status
        candidate.usable = effective_usable

        self._candidates.append(candidate)
        self._inconsistencies_by_index.append(list(dict.fromkeys(inconsistencies)))

        if not effective_usable:
            return self._best

        if self._best is None:
            self._best = candidate
            return self._best

        if self.comparison_key(candidate) > self.comparison_key(self._best):
            self._best = candidate
        return self._best

    def finalize(self) -> dict[str, Any]:
        """Return compact, structured candidate selection explainability metadata."""
        selected = self._best
        usable_candidates = [c for c in self._candidates if self._effective_usable(c)]
        entries: list[dict[str, Any]] = []

        for idx, cand in enumerate(self._candidates):
            effective_usable = self._effective_usable(cand)
            auth_status, _ = self._resolve_verification_status(cand)
            is_selected = selected is not None and cand.candidate_id == selected.candidate_id
            conf_val, _ = coerce_unit_float(getattr(cand.assessment, "confidence_score", 0.0), default=0.0)
            safe_conf = round(float(conf_val or 0.0), 4)
            cand_inconsistencies = (
                list(self._inconsistencies_by_index[idx])
                if idx < len(self._inconsistencies_by_index)
                else []
            )

            if not effective_usable:
                has_text = isinstance(cand.answer, str) and bool(cand.answer.strip())
                if not has_text:
                    reason = "Rejected: candidate returned an empty or whitespace-only answer."
                else:
                    evidence = cand.supporting_evidence if isinstance(cand.supporting_evidence, dict) else {}
                    reason = {
                        "known_incorrect": "Rejected: a correctness check found a defect.",
                        "missing_required_evidence": "Rejected: required evidence was missing.",
                    }.get(evidence.get("ineligibility_reason"), "Rejected: execution failed or candidate was marked unusable.")
            elif selected is None:
                reason = "Not selected: no usable candidate produced."
            elif is_selected:
                others = [c for c in usable_candidates if c.candidate_id != cand.candidate_id]
                if not others:
                    reason = f"Selected as the sole usable candidate (verification='{auth_status}')."
                else:
                    reason = (
                        f"Selected over {len(others)} other usable candidate(s) "
                        f"(verification='{auth_status}', "
                        f"confidence={safe_conf:.3f})."
                    )
            else:
                reason = (
                    f"Rejected in favor of {selected.candidate_id}: "
                    + self._explain_comparison(selected, cand)
                    + "."
                )

            raw_sup = getattr(cand, "supporting_evidence", None)
            safe_sup = diagnostic_json(raw_sup) if isinstance(raw_sup, dict) else {}
            entry: dict[str, Any] = {
                "candidate_id": cand.candidate_id,
                "attempt_number": cand.attempt_number,
                "attempt_kind": cand.attempt_kind,
                "model_tier": cand.model_tier,
                "query_type": cand.query_type,
                "verification_status": auth_status,
                "confidence_score": safe_conf,
                "usable": effective_usable,
                "selected": is_selected,
                "selection_reason": reason,
                "supporting_evidence": safe_sup,
            }
            if cand_inconsistencies:
                entry["metadata_inconsistencies"] = cand_inconsistencies
            entries.append(entry)

        if selected is not None:
            sel_status, _ = self._resolve_verification_status(selected)
            sel_conf_val, _ = coerce_unit_float(getattr(selected.assessment, "confidence_score", 0.0), default=0.0)
            sel_conf = round(float(sel_conf_val or 0.0), 4)
        else:
            sel_status = "failed"
            sel_conf = 0.0

        return {
            "selected_candidate_id": selected.candidate_id if selected else None,
            "selected_attempt_number": selected.attempt_number if selected else None,
            "selected_model_tier": selected.model_tier if selected else None,
            "selected_verification_status": sel_status,
            "selected_confidence_score": sel_conf,
            "selection_policy": self.SELECTION_POLICY,
            "candidates": entries,
        }
