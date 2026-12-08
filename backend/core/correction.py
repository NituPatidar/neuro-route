"""Structured corrective feedback schema and bounded context construction.

Budget coverage (`MAX_TOTAL_CORRECTION_CHARS = 3000`):
  Counts the compact JSON object containing the prior answer, issues and signals,
  including JSON delimiters, escaping and any verifier notes.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from backend.core.confidence import (
    _OPERATIONAL_ISSUE_RE,
    _classify_issues,
    ConfidenceAssessment,
    coerce_optional_bool,
    coerce_unit_float,
    normalized_verifier_verdict,
)

# Explicit bounds for corrective context payloads (characters / item counts).
# Keeps original user query, deterministic calculator outputs, and top retrieval chunks intact
# while preventing prompt bloat from long previous drafts or verbose verifier logs.
MAX_PREVIOUS_ANSWER_CHARS = 1800
MAX_VERIFICATION_ISSUES = 6
MAX_VERIFICATION_ISSUE_CHARS = 300
MAX_VERIFIER_NOTES_CHARS = 600
MAX_TOTAL_CORRECTION_CHARS = 3000

_TRUNCATION_SUFFIX = "\n...[truncated for context budget]"
_HEAD_TAIL_SEPARATOR = "\n...[truncated middle for context budget]...\n"

_VALID_STATUSES = {"passed", "partial", "unverified", "failed"}

_NUMERIC_DEFECT_RE = re.compile(
    r"\b(?:numeric(?:al)? (?:result|conclusion|disagreement|mismatch)|calculator-verified|"
    r"(?:vs|versus) expected|required.*financial value|expected\s+[-+]?\d)\b", re.IGNORECASE,
)
_GROUNDING_DEFECT_RE = re.compile(
    r"\b(?:grounding|similarity|retrieved\s+document|source|ungrounded|fabricat\w*)\b",
    re.IGNORECASE,
)
_COMPLETENESS_DEFECT_RE = re.compile(
    r"\b(?:too\s+brief|omits?|incomplete|missing\s+part|coverage|elaborat\w*|explanation)\b",
    re.IGNORECASE,
)


def _truncate_text(text: str, limit: int) -> tuple[str, bool]:
    cleaned = (text or "").strip()
    if limit <= 0:
        return "", bool(cleaned)
    if len(cleaned) <= limit:
        return cleaned, False
    if limit <= len(_TRUNCATION_SUFFIX):
        return cleaned[:limit], True
    keep = limit - len(_TRUNCATION_SUFFIX)
    return cleaned[:keep].rstrip() + _TRUNCATION_SUFFIX, True


def _truncate_head_tail(text: str, limit: int) -> tuple[str, bool]:
    """Truncate text while preserving both the opening framing and final conclusions/numbers."""
    cleaned = (text or "").strip()
    if limit <= 0:
        return "", bool(cleaned)
    if len(cleaned) <= limit:
        return cleaned, False

    sep_len = len(_HEAD_TAIL_SEPARATOR)
    if limit <= sep_len + 40:
        # Very tight budget: bias toward retaining the tail conclusion within limit
        return cleaned[-limit:], True

    available = limit - sep_len
    head_len = max(20, int(available * 0.40))
    tail_len = max(20, available - head_len)
    head = cleaned[:head_len].rstrip()
    tail = cleaned[-tail_len:].lstrip()
    combined = f"{head}{_HEAD_TAIL_SEPARATOR}{tail}"
    if len(combined) > limit:
        combined = combined[:limit]
    return combined, True


def _normalize_status(raw_status: Any) -> str:
    if isinstance(raw_status, str):
        cleaned = raw_status.strip().lower()
        if cleaned in _VALID_STATUSES:
            return cleaned
    return "unverified"


def _derive_defect_category(
    *,
    correction_category: str,
    verification_status: str,
    issues: list[str],
    signals: dict[str, Any],
) -> str:
    joined = " ".join(issues)
    if (
        signals.get("math_match") is False
        or signals.get("math_conclusion_ambiguous") is True
        or _NUMERIC_DEFECT_RE.search(joined)
    ):
        return "numeric_disagreement"

    overlap = signals.get("evidence_overlap_ratio")
    top_sim = signals.get("top_retrieval_score")
    if (
        (isinstance(overlap, (int, float)) and overlap < 0.15)
        or (isinstance(top_sim, (int, float)) and top_sim < 0.05)
        or _GROUNDING_DEFECT_RE.search(joined)
    ):
        return "grounding_defect"

    cov = signals.get("query_term_coverage")
    if (
        (signals.get("elaboration_expected") is True and _COMPLETENESS_DEFECT_RE.search(joined))
        or (isinstance(cov, (int, float)) and cov < 0.4)
        or _COMPLETENESS_DEFECT_RE.search(joined)
    ):
        return "completeness_defect"

    if signals.get("llm_verifier_completed") is True and (
        signals.get("llm_verifier_passed") is False
        or signals.get("llm_verifier_verdict") == "FAIL"
    ):
        return "llm_verification_defect"

    if verification_status == "failed":
        return "verification_failure"
    return correction_category


@dataclass(frozen=True)
class CorrectionContext:
    """Structured feedback payload derived from the triggering candidate's assessment."""

    previous_candidate_id: str
    previous_answer: str
    verification_status: str
    verification_issues: list[str]
    verification_signals: dict[str, Any]
    confidence_score: float
    correction_category: str
    defect_category: str = "verification_failure"
    answer_truncated: bool = False
    issues_truncated: bool = False
    notes_truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_candidate_id": self.previous_candidate_id,
            "previous_answer": self.previous_answer,
            "verification_status": self.verification_status,
            "verification_issues": list(self.verification_issues),
            "verification_signals": dict(self.verification_signals),
            "confidence_score": self.confidence_score,
            "correction_category": self.correction_category,
            "defect_category": self.defect_category,
            "answer_truncated": self.answer_truncated,
            "issues_truncated": self.issues_truncated,
            "notes_truncated": self.notes_truncated,
        }


def build_correction_context(
    *,
    previous_candidate_id: str,
    previous_answer: str,
    verification_status: str,
    confidence_score: float,
    verifier_metadata: dict[str, Any] | None,
    assessment: ConfidenceAssessment | None = None,
) -> CorrectionContext:
    """Build bounded, honest corrective feedback strictly from authoritative assessment signals.

    Filters out operational verifier/provider diagnostics so timeout or budget errors do not
    contaminate answer-revision prompts, preserves conclusions during long-answer truncation,
    and enforces MAX_TOTAL_CORRECTION_CHARS across answer + issues + serialized signals.
    """
    meta = verifier_metadata if isinstance(verifier_metadata, dict) else {}

    if assessment is not None:
        norm_status = _normalize_status(assessment.verification_status)
        conf_val, _ = coerce_unit_float(assessment.confidence_score, default=0.0)
        raw_issues_source = assessment.verification_issues
        raw_signals_obj = assessment.signals
    else:
        norm_status = _normalize_status(verification_status)
        conf_val, _ = coerce_unit_float(confidence_score, default=0.0)
        raw_issues_source = meta.get("issues")
        raw_signals_obj = meta.get("signals")

    safe_conf = round(float(conf_val or 0.0), 4)
    raw_issues = (
        [item.strip() for item in raw_issues_source if isinstance(item, str) and item.strip()]
        if isinstance(raw_issues_source, (list, tuple))
        else []
    )
    raw_signals = dict(raw_signals_obj) if isinstance(raw_signals_obj, dict) else {}

    # Identify operational verifier/provider flags (never exposed as answer-defect instructions)
    has_op_signal = bool(
        (isinstance(raw_signals.get("llm_verifier_error"), str) and raw_signals["llm_verifier_error"].strip())
        or raw_signals.get("llm_verifier_error") is True
        or (isinstance(raw_signals.get("llm_verifier_error_code"), str) and raw_signals["llm_verifier_error_code"].strip())
        or (isinstance(raw_signals.get("llm_verifier_skipped"), str) and raw_signals["llm_verifier_skipped"].strip())
        or raw_signals.get("llm_verifier_skipped") is True
        or raw_signals.get("llm_verifier_malformed") is True
        or raw_signals.get("verifier_component_failed") is True
        or raw_signals.get("verifier_budget_exhausted") is True
        or (assessment is not None and assessment.verification_unavailable)
    )
    llm_comp_raw, _ = coerce_optional_bool(raw_signals.get("llm_verifier_completed"))
    llm_pass_raw, _ = coerce_optional_bool(raw_signals.get("llm_verifier_passed"))
    math_raw, _ = coerce_optional_bool(raw_signals.get("math_match"))
    verdict = normalized_verifier_verdict(raw_signals)
    if has_op_signal or verdict in {"UNCERTAIN", "MALFORMED"}:
        llm_comp_raw, llm_pass_raw = None, None
    has_defect_signal = bool(
        math_raw is False
        or (llm_comp_raw is True and llm_pass_raw is False)
        or (assessment is not None and assessment.has_answer_quality_defect)
    )

    actionable_issues, _operational_issues = _classify_issues(
        raw_issues,
        has_structured_op=has_op_signal,
        has_structured_defect=has_defect_signal,
        llm_completed=llm_comp_raw,
    )
    actionable_issues.sort(key=lambda issue: (
        0 if _NUMERIC_DEFECT_RE.search(issue) else
        1 if _GROUNDING_DEFECT_RE.search(issue) else
        2 if _COMPLETENESS_DEFECT_RE.search(issue) else 3
    ))

    # Bound individual and total verification issues without inventing nonexistent findings
    bounded_issues: list[str] = []
    issues_truncated = len(actionable_issues) > MAX_VERIFICATION_ISSUES
    for issue in actionable_issues[:MAX_VERIFICATION_ISSUES]:
        truncate = _truncate_head_tail if _NUMERIC_DEFECT_RE.search(issue) else _truncate_text
        clipped, was_clipped = truncate(issue, MAX_VERIFICATION_ISSUE_CHARS)
        issues_truncated = issues_truncated or was_clipped
        if clipped:
            bounded_issues.append(clipped)

    # Validate and compact only relevant, non-operational signals
    compact_signals: dict[str, Any] = {}
    for bool_key in (
        "math_match",
        "elaboration_expected",
        "llm_verifier_completed",
        "llm_verifier_inconclusive",
        "llm_verifier_malformed",
        "math_conclusion_ambiguous",
    ):
        if bool_key in raw_signals:
            bval, b_malf = coerce_optional_bool(raw_signals.get(bool_key))
            if not b_malf and bval is not None:
                compact_signals[bool_key] = bval

    if "llm_verifier_passed" in raw_signals:
        p_val, p_malf = coerce_optional_bool(raw_signals.get("llm_verifier_passed"))
        # Do not propagate uncompleted positive approval
        if not p_malf and p_val is not None and llm_comp_raw is True and (
            (p_val is False and verdict != "PASS") or (p_val is True and verdict != "FAIL")
        ):
            compact_signals["llm_verifier_passed"] = p_val

    for float_key in ("evidence_overlap_ratio", "top_retrieval_score", "query_term_coverage"):
        if float_key in raw_signals:
            fval, f_malf = coerce_unit_float(raw_signals.get(float_key), default=None)
            if not f_malf and fval is not None:
                compact_signals[float_key] = round(float(fval), 4)

    if verdict in {"PASS", "FAIL"} and llm_comp_raw is True:
        compact_signals["llm_verifier_verdict"] = verdict

    # Include verifier notes only when non-operational and bounded
    notes_truncated = False
    raw_notes = raw_signals.get("llm_verifier_notes")
    if isinstance(raw_notes, str) and raw_notes.strip() and not has_op_signal:
        cleaned_notes = raw_notes.strip()
        if not _OPERATIONAL_ISSUE_RE.search(cleaned_notes):
            clipped_notes, notes_truncated = _truncate_text(cleaned_notes, MAX_VERIFIER_NOTES_CHARS)
            if clipped_notes:
                compact_signals["llm_verifier_notes"] = clipped_notes

    if norm_status == "failed" or has_defect_signal or bool(bounded_issues):
        correction_category = "verification_failure"
    elif norm_status in {"partial", "unverified"}:
        correction_category = "incomplete_verification"
    else:
        correction_category = "low_confidence"

    defect_category = _derive_defect_category(
        correction_category=correction_category,
        verification_status=norm_status,
        issues=bounded_issues,
        signals=compact_signals,
    )

    # Strictly enforce combined payload budget across issues + serialized signals + previous_answer
    def payload_size(answer: str) -> int:
        return len(json.dumps(
            {"previous_answer": answer, "verification_issues": bounded_issues,
             "verification_signals": compact_signals},
            ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        ))

    if payload_size("") > MAX_TOTAL_CORRECTION_CHARS and "llm_verifier_notes" in compact_signals:
        compact_signals.pop("llm_verifier_notes", None)
        notes_truncated = True

    while bounded_issues and payload_size("") > MAX_TOTAL_CORRECTION_CHARS:
        bounded_issues.pop()
        issues_truncated = True

    remaining_for_answer = MAX_TOTAL_CORRECTION_CHARS - payload_size("")
    answer_budget = min(MAX_PREVIOUS_ANSWER_CHARS, remaining_for_answer)
    answer = previous_answer if isinstance(previous_answer, str) else ""
    bounded_answer, answer_truncated = _truncate_head_tail(answer, answer_budget)
    while payload_size(bounded_answer) > MAX_TOTAL_CORRECTION_CHARS:
        overflow = payload_size(bounded_answer) - MAX_TOTAL_CORRECTION_CHARS
        answer_budget = max(0, answer_budget - max(1, overflow // 2))
        bounded_answer, answer_truncated = _truncate_head_tail(answer, answer_budget)
    assert payload_size(bounded_answer) <= MAX_TOTAL_CORRECTION_CHARS

    return CorrectionContext(
        previous_candidate_id=previous_candidate_id,
        previous_answer=bounded_answer,
        verification_status=norm_status,
        verification_issues=bounded_issues,
        verification_signals=compact_signals,
        confidence_score=safe_conf,
        correction_category=correction_category,
        defect_category=defect_category,
        answer_truncated=answer_truncated,
        issues_truncated=issues_truncated,
        notes_truncated=notes_truncated,
    )
