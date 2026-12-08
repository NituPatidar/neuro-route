"""Execution budget enforcement and budget-aware timeout allocation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, fields
from typing import Callable


@dataclass(frozen=True)
class BudgetPolicyConfig:
    """Configurable per-category timeout caps, reserves, and minimum call thresholds."""

    complex_primary_timeout_seconds: float = 18.0
    complex_fallback_reserve_seconds: float = 7.0
    complex_verification_reserve_seconds: float = 5.0
    min_provider_timeout_seconds: float = 0.5

    # Category-specific defaults (primary cap, fallback reserve, verification reserve)
    verification_primary_timeout_seconds: float = 14.0
    verification_fallback_reserve_seconds: float = 6.0
    verification_reserve_seconds: float = 4.0

    rag_primary_timeout_seconds: float = 16.0
    rag_fallback_reserve_seconds: float = 5.0
    rag_verification_reserve_seconds: float = 0.25

    calculation_primary_timeout_seconds: float = 12.0
    calculation_fallback_reserve_seconds: float = 4.0
    calculation_verification_reserve_seconds: float = 0.25

    simple_primary_timeout_seconds: float = 22.0
    simple_fallback_reserve_seconds: float = 3.0
    simple_verification_reserve_seconds: float = 0.0

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
                raise ValueError(f"{item.name} must be finite and nonnegative.")
        if self.min_provider_timeout_seconds <= 0:
            raise ValueError("The minimum provider timeout must be positive.")

    def profile_for(self, query_type: str) -> tuple[float, float, float]:
        """Return (primary_cap_s, fallback_reserve_s, verification_reserve_s) for query_type."""
        profiles = {
            "COMPLEX_REASONING": (
                self.complex_primary_timeout_seconds,
                self.complex_fallback_reserve_seconds,
                self.complex_verification_reserve_seconds,
            ),
            "VERIFICATION_REQUIRED": (
                self.verification_primary_timeout_seconds,
                self.verification_fallback_reserve_seconds,
                self.verification_reserve_seconds,
            ),
            "DOCUMENT_RETRIEVAL": (
                self.rag_primary_timeout_seconds,
                self.rag_fallback_reserve_seconds,
                self.rag_verification_reserve_seconds,
            ),
            "CALCULATION": (
                self.calculation_primary_timeout_seconds,
                self.calculation_fallback_reserve_seconds,
                self.calculation_verification_reserve_seconds,
            ),
            "SIMPLE": (
                self.simple_primary_timeout_seconds,
                self.simple_fallback_reserve_seconds,
                self.simple_verification_reserve_seconds,
            ),
        }
        return profiles.get(
            query_type,
            (
                self.simple_primary_timeout_seconds,
                self.simple_fallback_reserve_seconds,
                self.simple_verification_reserve_seconds,
            ),
        )


@dataclass(frozen=True)
class BudgetAllocation:
    """Budget-aware timeout allocation for a single component invocation."""

    timeout_seconds: float
    remaining_seconds: float
    component_cap_seconds: float
    reserved_for_fallback_seconds: float
    reserved_for_verification_seconds: float
    sufficient_for_call: bool
    reason: str


@dataclass
class ExecutionBudget:
    """Tracks elapsed time, retries, escalations, and computes dynamic step timeouts."""

    max_retries: int = 1
    max_escalations: int = 2
    max_execution_time_seconds: float = 30.0
    retries_used: int = 0
    escalations_used: int = 0
    started_at: float | None = None
    clock: Callable[[], float] = field(default=time.perf_counter, repr=False)

    def __post_init__(self) -> None:
        for value in (self.max_retries, self.max_escalations, self.retries_used, self.escalations_used):
            if type(value) is not int or value < 0:
                raise ValueError("Retry and escalation counters must be nonnegative integers.")
        if type(self.max_execution_time_seconds) not in {int, float} or not math.isfinite(self.max_execution_time_seconds) or self.max_execution_time_seconds < 0:
            raise ValueError("The request deadline must be finite and nonnegative.")
        if self.started_at is None:
            self.started_at = self.clock()
        if not math.isfinite(self.started_at):
            raise ValueError("The budget clock must start at a finite time.")

    def elapsed_seconds(self) -> float:
        assert self.started_at is not None
        now = self.clock()
        return max(0.0, now - self.started_at) if math.isfinite(now) else self.max_execution_time_seconds

    def remaining_seconds(self) -> float:
        return max(0.0, self.max_execution_time_seconds - self.elapsed_seconds())

    def time_exhausted(self) -> bool:
        return self.elapsed_seconds() >= self.max_execution_time_seconds

    def can_retry(self, min_remaining_seconds: float = 0.0) -> bool:
        return (
            self.retries_used < self.max_retries
            and not self.time_exhausted()
            and self.remaining_seconds() >= min_remaining_seconds
        )

    def can_escalate(self, min_remaining_seconds: float = 0.0) -> bool:
        return (
            self.escalations_used < self.max_escalations
            and not self.time_exhausted()
            and self.remaining_seconds() >= min_remaining_seconds
        )

    def consume_retry(self) -> None:
        self.retries_used += 1

    def consume_escalation(self) -> None:
        self.escalations_used += 1

    def allocate_step_timeout(
        self,
        *,
        component_name: str,
        component_timeout_seconds: float,
        query_type: str,
        is_baseline: bool,
        is_primary_attempt: bool,
        is_retry: bool = False,
        has_alternative_model: bool,
        verification_pending: bool,
        requires_llm_verification: bool,
        policy: BudgetPolicyConfig | None = None,
        preserve_verification_reserve: bool = False,
    ) -> BudgetAllocation:
        """Compute timeout immediately before component invocation without stale values or floors."""
        cfg = policy or BudgetPolicyConfig()
        remaining = self.remaining_seconds()
        if not math.isfinite(component_timeout_seconds) or component_timeout_seconds <= 0:
            return BudgetAllocation(0.0, remaining, 0.0, 0.0, 0.0, False, "Component timeout is invalid.")
        min_provider = max(0.0, cfg.min_provider_timeout_seconds)

        if remaining <= 0.0:
            return BudgetAllocation(
                timeout_seconds=0.0,
                remaining_seconds=0.0,
                component_cap_seconds=component_timeout_seconds,
                reserved_for_fallback_seconds=0.0,
                reserved_for_verification_seconds=0.0,
                sufficient_for_call=False,
                reason="Request execution time budget exhausted.",
            )

        # Non-LLM local components are bounded strictly by remaining request time
        if component_name in {"calculator", "rag_pipeline"}:
            timeout = min(float(component_timeout_seconds), remaining)
            return BudgetAllocation(
                timeout_seconds=round(timeout, 4),
                remaining_seconds=round(remaining, 4),
                component_cap_seconds=float(component_timeout_seconds),
                reserved_for_fallback_seconds=0.0,
                reserved_for_verification_seconds=0.0,
                sufficient_for_call=timeout > 0.0,
                reason="Local component bounded by remaining request budget.",
            )

        # Verifier: always allow deterministic rule checks while bounding optional LLM call by remaining time
        if component_name == "verifier":
            timeout = min(float(component_timeout_seconds), remaining)
            return BudgetAllocation(
                timeout_seconds=round(timeout, 4),
                remaining_seconds=round(remaining, 4),
                component_cap_seconds=float(component_timeout_seconds),
                reserved_for_fallback_seconds=0.0,
                reserved_for_verification_seconds=0.0,
                sufficient_for_call=timeout > 0.0,
                reason="Verifier bounded by remaining request budget.",
            )

        # Baseline execution must not acquire adaptive reserves or fallback behavior
        if is_baseline:
            timeout = min(float(component_timeout_seconds), remaining)
            sufficient = timeout >= min_provider
            return BudgetAllocation(
                timeout_seconds=round(timeout, 4),
                remaining_seconds=round(remaining, 4),
                component_cap_seconds=float(component_timeout_seconds),
                reserved_for_fallback_seconds=0.0,
                reserved_for_verification_seconds=0.0,
                sufficient_for_call=sufficient,
                reason=(
                    "Baseline execution bounded by component timeout and remaining budget."
                    if sufficient
                    else "Insufficient remaining budget for baseline provider call."
                ),
            )

        primary_cap, base_fallback_reserve, base_ver_reserve = cfg.profile_for(query_type)

        # Verification reserve applies only when verification is pending after this step
        if verification_pending:
            ver_reserve = max(base_ver_reserve, min_provider) if requires_llm_verification else min(base_ver_reserve, 0.25)
        else:
            ver_reserve = 0.0

        # Fallback reserve applies only on primary attempt when an alternative model is genuinely available
        if is_primary_attempt and has_alternative_model and self.can_escalate():
            fallback_reserve = base_fallback_reserve
        else:
            fallback_reserve = 0.0

        effective_component_cap = float(component_timeout_seconds)
        if is_primary_attempt and has_alternative_model:
            effective_component_cap = min(effective_component_cap, primary_cap)

        available_after_reserves = remaining - fallback_reserve - ver_reserve
        if remaining >= min_provider and available_after_reserves < min_provider:
            # An authorized retry uses the same rule as the first attempt. Give it a viable
            # allocation before holding time for a possible fallback. Retry limits still apply.
            fallback_reserve = 0.0
            available_after_reserves = remaining - ver_reserve
            if available_after_reserves < min_provider and not preserve_verification_reserve:
                ver_reserve = 0.0
                available_after_reserves = remaining

        allocated = min(effective_component_cap, max(0.0, available_after_reserves), remaining)
        sufficient = allocated >= min_provider and remaining >= min_provider

        return BudgetAllocation(
            timeout_seconds=allocated,
            remaining_seconds=remaining,
            component_cap_seconds=effective_component_cap,
            reserved_for_fallback_seconds=round(fallback_reserve, 4),
            reserved_for_verification_seconds=round(ver_reserve, 4),
            sufficient_for_call=sufficient,
            reason=(
                f"Allocated {allocated:.2f}s (remaining={remaining:.2f}s, "
                f"fallback_reserve={fallback_reserve:.2f}s, verification_reserve={ver_reserve:.2f}s)."
                if sufficient
                else (
                    f"Insufficient time budget{' for retry' if is_retry else ''} "
                    f"(remaining={remaining:.2f}s, allocated={allocated:.2f}s, "
                    f"min_required={min_provider:.2f}s, fallback_reserve={fallback_reserve:.2f}s, "
                    f"verification_reserve={ver_reserve:.2f}s)."
                )
            ),
        )
