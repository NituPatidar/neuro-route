"""Failure-aware, evidence-aware, availability-aware, and budget-aware escalation policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from backend.core.budget_manager import BudgetPolicyConfig, ExecutionBudget
from backend.core.confidence import ConfidenceAssessment
from backend.core.router import RoutingDecision, distinct_model_components

if TYPE_CHECKING:
    from backend.components.registry import ComponentRegistry

_LLM_TIERS = {"fast_llm", "advanced_llm"}


@dataclass(frozen=True)
class OperationalFailureInfo:
    """Captures an operational provider or budget failure from an execution attempt."""

    component_name: str
    error_code: str
    error_message: str
    retryable: bool
    is_timeout: bool = False


@dataclass
class EscalationDecision:
    should_escalate: bool
    reason: str
    next_pipeline: list[str]
    decision_type: str = "none"  # "none" | "escalation" | "fallback" | "corrective_escalation"
    failure_category: str = "none"  # "none" | "answer_quality" | "operational_provider_failure" | "operational_verification_failure" | "insufficient_supporting_evidence" | "low_confidence" | "budget_exhausted" | "limit_reached" | "no_eligible_target"
    trigger_error_code: str | None = None
    decision_reason_code: str = "successful_completion"


def _extract_llm_tier(pipeline: list[str]) -> str | None:
    for step in pipeline:
        if step in _LLM_TIERS:
            return step
    return None


def _preserves_required_evidence(
    *,
    candidate: list[str],
    current_pipeline: list[str],
    routing: RoutingDecision,
) -> bool:
    baseline_steps = set(current_pipeline) | set(routing.pipeline)
    if routing.verification_required and "verifier" in baseline_steps and "verifier" not in candidate:
        return False
    for req_step in ("calculator", "rag_pipeline"):
        if req_step in baseline_steps and req_step not in candidate:
            return False
    return True


def _target_is_eligible(
    *,
    candidate: list[str],
    current_llm: str | None,
    current_pipeline: list[str],
    routing: RoutingDecision,
    tried_models: set[str],
    failed_models: set[str],
    registry: ComponentRegistry | None,
    is_corrective: bool,
    required_llm_tier: str | None = None,
    target_available: Callable[[str], bool] | None = None,
) -> tuple[bool, str | None]:
    """Validate candidate pipeline against routing metadata, live registry, model distinctness, and evidence."""
    if not candidate:
        return False, None

    if not _preserves_required_evidence(
        candidate=candidate,
        current_pipeline=current_pipeline,
        routing=routing,
    ):
        return False, None

    target_llm = _extract_llm_tier(candidate)
    if target_llm is None:
        return False, None
    if required_llm_tier is not None and target_llm != required_llm_tier:
        return False, None

    unavailable_map = getattr(routing, "unavailable_components", {}) or {}
    if target_llm in unavailable_map:
        return False, None
    if target_llm in failed_models:
        return False, None

    if not is_corrective:
        if target_llm == current_llm or target_llm in tried_models:
            return False, None

    if registry is not None:
        target_comp = registry.get(target_llm)
        if target_comp is None or not target_comp.is_available()[0]:
            return False, None
        if not is_corrective and current_llm is not None:
            current_comp = registry.get(current_llm)
            if current_comp is not None and not distinct_model_components(target_comp, current_comp):
                return False, None

    if target_available is not None and not target_available(target_llm):
        return False, None
    return True, target_llm


def _has_budget_for_quality_step(
    *,
    target_llm: str,
    target_pipeline: list[str],
    routing: RoutingDecision,
    budget: ExecutionBudget,
    budget_policy: BudgetPolicyConfig | None,
    min_provider_timeout_seconds: float,
    registry: ComponentRegistry | None,
) -> tuple[bool, str]:
    """Determine if enough budget remains for model execution AND required verification."""
    policy = budget_policy or BudgetPolicyConfig(
        min_provider_timeout_seconds=min_provider_timeout_seconds
    )
    comp_cap = float(budget.max_execution_time_seconds)
    if registry is not None:
        comp = registry.get(target_llm)
        if comp is not None:
            comp_cap = float(getattr(comp, "timeout_seconds", comp_cap))

    alloc = budget.allocate_step_timeout(
        component_name=target_llm,
        component_timeout_seconds=comp_cap,
        query_type=routing.query_type,
        is_baseline=False,
        is_primary_attempt=False,
        is_retry=False,
        has_alternative_model=False,
        verification_pending=("verifier" in target_pipeline),
        requires_llm_verification=routing.use_llm_verifier,
        policy=policy,
        preserve_verification_reserve=bool(routing.verification_required),
    )
    return alloc.sufficient_for_call, alloc.reason


def _verification_remains_feasible(
    *,
    assessment: ConfidenceAssessment,
    target_pipeline: list[str],
    routing: RoutingDecision,
    registry: ComponentRegistry | None,
    has_calculator_output: bool | None,
    has_retrieved_chunks: bool | None,
) -> bool:
    """When verification failed operationally alongside a genuine defect, check if checking the fix is feasible."""
    sigs = dict(assessment.signals or {})
    deterministic_feasible = bool(
        sigs.get("math_match") is False
        or has_calculator_output is True
        or has_retrieved_chunks is True
        or routing.query_type in {"CALCULATION", "DOCUMENT_RETRIEVAL"}
    )
    if deterministic_feasible:
        return True

    unavailable_map = getattr(routing, "unavailable_components", {}) or {}
    if "verifier" in unavailable_map:
        return False
    if "verifier" not in target_pipeline:
        return not routing.verification_required
    if registry is not None:
        ver_comp = registry.get("verifier")
        if ver_comp is None or not ver_comp.is_available()[0]:
            return False
    return True


class EscalationManager:
    """Determines whether to escalate, correct, fall back, or stop using structured evidence and budget."""

    def decide(
        self,
        *,
        assessment: ConfidenceAssessment,
        routing: RoutingDecision,
        current_pipeline: list[str],
        budget: ExecutionBudget,
        attempt_failure: OperationalFailureInfo | None = None,
        attempted_models: set[str] | None = None,
        failed_operational_models: set[str] | None = None,
        corrective_retries_used: int = 0,
        max_corrective_retries: int = 1,
        min_provider_timeout_seconds: float = 0.5,
        registry: ComponentRegistry | None = None,
        budget_policy: BudgetPolicyConfig | None = None,
        has_usable_candidate: bool | None = None,
        has_calculator_output: bool | None = None,
        has_retrieved_chunks: bool | None = None,
        target_available: Callable[[str], bool] | None = None,
    ) -> EscalationDecision:
        tried_models = set(attempted_models or ())
        failed_models = set(failed_operational_models or ())
        current_llm = _extract_llm_tier(current_pipeline)
        min_provider = (
            budget_policy.min_provider_timeout_seconds
            if budget_policy is not None
            else min_provider_timeout_seconds
        )

        # ------------------------------------------------------------------
        # 1. Operational provider failure pathway (no usable answer from step)
        # ------------------------------------------------------------------
        if attempt_failure is not None:
            if attempt_failure.error_code == "budget_timeout":
                return EscalationDecision(
                    should_escalate=False,
                    reason=f"{attempt_failure.component_name} was not called. {attempt_failure.error_message}",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="budget_exhausted",
                    trigger_error_code="budget_timeout",
                    decision_reason_code="budget_exhausted",
                )
            if not attempt_failure.retryable or attempt_failure.error_code in {
                "invalid_credentials", "missing_credentials", "invalid_request", "bad_request", "permission_denied",
                "authentication_error",
            }:
                return EscalationDecision(
                    should_escalate=False,
                    reason=(
                        f"Non-retryable provider failure ({attempt_failure.error_code}) on "
                        f"{attempt_failure.component_name}; terminating without additional provider calls."
                    ),
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="operational_provider_failure",
                    trigger_error_code=attempt_failure.error_code,
                    decision_reason_code="operational_provider_failure",
                )

            if budget.time_exhausted() or budget.remaining_seconds() < min_provider:
                return EscalationDecision(
                    should_escalate=False,
                    reason="Execution budget exhausted or insufficient time remaining for operational fallback.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="budget_exhausted",
                    trigger_error_code=attempt_failure.error_code,
                    decision_reason_code="budget_exhausted",
                )

            if not budget.can_escalate(min_provider) or budget.escalations_used >= routing.max_escalations:
                return EscalationDecision(
                    should_escalate=False,
                    reason="Escalation budget or routing escalation limit reached; cannot fall back.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="limit_reached",
                    trigger_error_code=attempt_failure.error_code,
                    decision_reason_code="escalation_limit_reached",
                )

            # Operational fallback only uses authorized fallback candidates; never bypass distinct-model protection
            authorized_fallbacks: list[list[str]] = []
            if routing.fallback_pipeline:
                authorized_fallbacks.append(list(routing.fallback_pipeline))
                # If preferred fallback failed validation while an authorized distinct escalation_pipeline exists, inspect it too
                if current_llm == "fast_llm" and routing.escalation_pipeline and registry is not None:
                    authorized_fallbacks.append(list(routing.escalation_pipeline))
            elif current_llm == "fast_llm" and routing.escalation_pipeline and registry is not None:
                # Only evaluate escalation_pipeline as fallback when live registry confirms distinct models
                # (when fallback_pipeline was intentionally empty due to same-model config, this still rejects)
                pass

            for cand_pipe in authorized_fallbacks:
                ok, target_llm = _target_is_eligible(
                    candidate=cand_pipe,
                    current_llm=current_llm,
                    current_pipeline=current_pipeline,
                    routing=routing,
                    tried_models=tried_models,
                    failed_models=failed_models,
                    registry=registry,
                    is_corrective=False,
                    target_available=target_available,
                )
                if ok and target_llm is not None:
                    return EscalationDecision(
                        should_escalate=True,
                        reason=(
                            f"Operational provider failure ({attempt_failure.error_code}) on {current_llm}; "
                            f"falling back to {target_llm}."
                        ),
                        next_pipeline=cand_pipe,
                        decision_type="fallback",
                        failure_category="operational_provider_failure",
                        trigger_error_code=attempt_failure.error_code,
                        decision_reason_code="operational_provider_failure",
                    )

            return EscalationDecision(
                should_escalate=False,
                reason="No untried, distinct, healthy alternative model available for operational fallback.",
                next_pipeline=[],
                decision_type="none",
                failure_category="no_eligible_target",
                trigger_error_code=attempt_failure.error_code,
                decision_reason_code="no_eligible_target",
            )

        # ------------------------------------------------------------------
        # 2. Structured evidence & verification assessment pathway
        # ------------------------------------------------------------------
        ver_status = assessment.verification_status
        has_defect = bool(assessment.has_answer_quality_defect)
        ver_unavail = bool(assessment.verification_unavailable)
        reason_codes = set(assessment.assessment_reason_codes or [])
        limitations = set(assessment.confidence_limitations or [])
        sigs = dict(assessment.signals or {})

        # C. Operational verification failure WITHOUT demonstrated answer defects:
        # Preserve usable answer & incomplete status; do NOT regenerate solely due to verifier outage/timeout.
        if ver_unavail and not has_defect:
            return EscalationDecision(
                should_escalate=False,
                reason=(
                    "Verification could not complete due to operational unavailability or timeout, "
                    "with no demonstrated answer defect; preserving existing usable candidate."
                ),
                next_pipeline=[],
                decision_type="none",
                failure_category="operational_verification_failure",
                decision_reason_code="operational_verification_failure",
            )

        # A. Sufficiently verified answer without demonstrated defects
        if ver_status == "passed" and not has_defect and not assessment.should_escalate:
            return EscalationDecision(
                should_escalate=False,
                reason="Answer passed verification without demonstrated defects and met confidence thresholds.",
                next_pipeline=[],
                decision_type="none",
                failure_category="none",
                decision_reason_code="successful_completion",
            )

        # Determine whether there is a defensible, actionable reason for quality escalation / correction
        trigger_reason_code: str | None = None
        actionable_defect_or_gap = False

        if has_defect:
            trigger_reason_code = "answer_quality_defect"
            actionable_defect_or_gap = True
        elif "insufficient_supporting_evidence" in reason_codes:
            missing_docs = "missing_retrieval_evidence" in limitations or (
                routing.query_type == "DOCUMENT_RETRIEVAL" and has_retrieved_chunks is False
            )
            missing_calc = "missing_deterministic_calculation_evidence" in limitations or (
                routing.query_type == "CALCULATION" and has_calculator_output is False
            )
            if missing_docs or missing_calc:
                # Unrecoverable missing underlying evidence: stronger LLM cannot invent documents/tools
                return EscalationDecision(
                    should_escalate=False,
                    reason=(
                        "Insufficient underlying retrieval or deterministic calculation evidence; "
                        "additional generation cannot recover missing source evidence."
                    ),
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="insufficient_supporting_evidence",
                    decision_reason_code="insufficient_supporting_evidence",
                )
            # Tool evidence DOES exist in context, but answer failed to confirm/ground against it
            trigger_reason_code = "insufficient_supporting_evidence"
            actionable_defect_or_gap = True
        elif ver_status in {"partial", "unverified"}:
            if sigs.get("math_conclusion_ambiguous") is True:
                trigger_reason_code = "answer_quality_defect"
                actionable_defect_or_gap = True
            elif current_llm == "fast_llm" and routing.verification_required:
                trigger_reason_code = "incomplete_verification"
                actionable_defect_or_gap = True
            else:
                return EscalationDecision(
                    should_escalate=False,
                    reason=(
                        "Verification remained incomplete without an actionable answer defect; "
                        "preserving existing candidate and uncertainty disclosure."
                    ),
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="incomplete_verification",
                    decision_reason_code="incomplete_verification",
                )
        elif ver_status == "passed" and not has_defect and assessment.should_escalate:
            if current_llm == "fast_llm" and routing.verification_required and routing.query_type == "CALCULATION":
                # Retain the configured calculation threshold behavior for existing callers.
                trigger_reason_code = "low_heuristic_confidence"
            else:
                return EscalationDecision(
                    should_escalate=False,
                    reason="Answer passed verification. The heuristic score alone does not justify regeneration.",
                    next_pipeline=[],
                    failure_category="low_confidence",
                    decision_reason_code="low_heuristic_confidence",
                )

        if trigger_reason_code is None:
            return EscalationDecision(
                should_escalate=False,
                reason="No actionable answer defect or recoverable evidence gap found.",
                next_pipeline=[],
                decision_type="none",
                failure_category="none",
                decision_reason_code="successful_completion",
            )

        # ------------------------------------------------------------------
        # 3. Execute quality escalation (fast -> advanced) or corrective step (advanced -> advanced)
        # ------------------------------------------------------------------
        if current_llm == "fast_llm":
            if budget.time_exhausted() or budget.remaining_seconds() < min_provider:
                return EscalationDecision(
                    should_escalate=False,
                    reason="Execution budget exhausted or insufficient time remaining for quality escalation.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="budget_exhausted",
                    decision_reason_code="budget_exhausted",
                )

            if not budget.can_escalate(min_provider) or budget.escalations_used >= routing.max_escalations:
                return EscalationDecision(
                    should_escalate=False,
                    reason="Escalation budget or routing escalation limit reached.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="limit_reached",
                    decision_reason_code="escalation_limit_reached",
                )

            next_pipe = list(routing.escalation_pipeline)
            ok, target_llm = _target_is_eligible(
                candidate=next_pipe,
                current_llm=current_llm,
                current_pipeline=current_pipeline,
                routing=routing,
                tried_models=tried_models,
                failed_models=failed_models,
                registry=registry,
                is_corrective=False,
                required_llm_tier="advanced_llm",
                target_available=target_available,
            )
            if not ok or target_llm is None:
                return EscalationDecision(
                    should_escalate=False,
                    reason="No distinct, healthy, untried advanced model available for quality escalation.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="no_eligible_target",
                    decision_reason_code="no_eligible_target",
                )

            if ver_unavail and not _verification_remains_feasible(
                assessment=assessment,
                target_pipeline=next_pipe,
                routing=routing,
                registry=registry,
                has_calculator_output=has_calculator_output,
                has_retrieved_chunks=has_retrieved_chunks,
            ):
                return EscalationDecision(
                    should_escalate=False,
                    reason="Verification infrastructure is unavailable and cannot validate escalated generation.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="operational_verification_failure",
                    decision_reason_code="operational_verification_failure",
                )

            has_budget, budget_reason = _has_budget_for_quality_step(
                target_llm=target_llm,
                target_pipeline=next_pipe,
                routing=routing,
                budget=budget,
                budget_policy=budget_policy,
                min_provider_timeout_seconds=min_provider,
                registry=registry,
            )
            if not has_budget:
                return EscalationDecision(
                    should_escalate=False,
                    reason=(
                        "Insufficient remaining execution budget for escalation and required verification "
                        f"({budget_reason}); preserving existing candidate."
                    ),
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="budget_exhausted",
                    decision_reason_code="budget_exhausted",
                )

            return EscalationDecision(
                should_escalate=True,
                reason=(
                    f"Escalating from {current_pipeline} to {next_pipe} due to {trigger_reason_code} "
                    f"(confidence={assessment.confidence_score:.2f}, verification={ver_status})."
                ),
                next_pipeline=next_pipe,
                decision_type="escalation",
                failure_category="answer_quality",
                decision_reason_code=trigger_reason_code,
            )

        if current_llm == "advanced_llm":
            if not actionable_defect_or_gap:
                return EscalationDecision(
                    should_escalate=False,
                    reason="No actionable answer defect on advanced model; low confidence alone does not trigger correction.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="low_confidence",
                    decision_reason_code="low_heuristic_confidence",
                )

            if corrective_retries_used >= max_corrective_retries:
                return EscalationDecision(
                    should_escalate=False,
                    reason="Maximum advanced-model corrective attempt limit reached.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="limit_reached",
                    decision_reason_code="corrective_limit_reached",
                )

            if budget.time_exhausted() or budget.remaining_seconds() < min_provider:
                return EscalationDecision(
                    should_escalate=False,
                    reason="Execution budget exhausted or insufficient time remaining for corrective attempt.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="budget_exhausted",
                    decision_reason_code="budget_exhausted",
                )

            # E29: Allow advanced corrective generation even after fast->advanced escalation
            # as long as global budget and routing escalation limit permit another attempt.
            if not budget.can_escalate(min_provider) or budget.escalations_used >= routing.max_escalations:
                return EscalationDecision(
                    should_escalate=False,
                    reason="Global or routing escalation limit reached; corrective attempt not permitted.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="limit_reached",
                    decision_reason_code="escalation_limit_reached",
                )

            corr_pipe = list(current_pipeline)
            ok, target_llm = _target_is_eligible(
                candidate=corr_pipe,
                current_llm=current_llm,
                current_pipeline=current_pipeline,
                routing=routing,
                tried_models=tried_models,
                failed_models=failed_models,
                registry=registry,
                is_corrective=True,
                required_llm_tier="advanced_llm",
                target_available=target_available,
            )
            if not ok or target_llm is None:
                return EscalationDecision(
                    should_escalate=False,
                    reason="Advanced model is unavailable or required evidence path is missing for correction.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="no_eligible_target",
                    decision_reason_code="no_eligible_target",
                )

            if ver_unavail and not _verification_remains_feasible(
                assessment=assessment,
                target_pipeline=corr_pipe,
                routing=routing,
                registry=registry,
                has_calculator_output=has_calculator_output,
                has_retrieved_chunks=has_retrieved_chunks,
            ):
                return EscalationDecision(
                    should_escalate=False,
                    reason="Verification infrastructure is unavailable and cannot validate corrective generation.",
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="operational_verification_failure",
                    decision_reason_code="operational_verification_failure",
                )

            has_budget, budget_reason = _has_budget_for_quality_step(
                target_llm=target_llm,
                target_pipeline=corr_pipe,
                routing=routing,
                budget=budget,
                budget_policy=budget_policy,
                min_provider_timeout_seconds=min_provider,
                registry=registry,
            )
            if not has_budget:
                return EscalationDecision(
                    should_escalate=False,
                    reason=(
                        "Insufficient remaining execution budget for corrective generation and required verification "
                        f"({budget_reason}); preserving existing candidate."
                    ),
                    next_pipeline=[],
                    decision_type="none",
                    failure_category="budget_exhausted",
                    decision_reason_code="budget_exhausted",
                )

            return EscalationDecision(
                should_escalate=True,
                reason=(
                    f"Initiating bounded corrective reasoning on advanced_llm for {trigger_reason_code} "
                    f"(confidence={assessment.confidence_score:.2f}, verification={ver_status})."
                ),
                next_pipeline=corr_pipe,
                decision_type="corrective_escalation",
                failure_category="answer_quality",
                decision_reason_code=trigger_reason_code,
            )

        return EscalationDecision(
            should_escalate=False,
            reason="No eligible execution pathway available for escalation.",
            next_pipeline=[],
            decision_type="none",
            failure_category="no_eligible_target",
            decision_reason_code="no_eligible_target",
        )
