"""Execution manager orchestrating classification, routing, execution, verification, and escalation."""

from __future__ import annotations

import json
import math
import random
import time
import uuid
from datetime import datetime, timezone
from functools import partial
from typing import Any, Callable

from backend.components.base import ComponentResult
from backend.components.calculator import CalculatorComponent, render_calculation_working
from backend.components.registry import ComponentRegistry
from backend.components.verifier import _validate_numeric_answer
from backend.config import Config
from backend.core.budget_manager import BudgetPolicyConfig, ExecutionBudget
from backend.core.candidate_selector import CandidateSelector, ExecutionCandidate
from backend.core.classifier import ClassificationResult, ComplexityEstimator, calculation_text
from backend.core.confidence import ConfidenceAssessment, ConfidenceEvaluator, diagnostic_json
from backend.core.correction import build_correction_context
from backend.core.escalation import EscalationManager, OperationalFailureInfo
from backend.core.router import DynamicRouter, RoutingDecision, distinct_model_components
from backend.core.model_availability import ModelAvailability
from backend.core.routing_model import load_classifier
from backend.database.models import ExecutionRecord, RequestRecord, ResponseRecord
from backend.database.repositories import RequestRepository

_LLM_TIERS = {"fast_llm", "advanced_llm"}


def _check_calculator_result(query: str, result: ComponentResult) -> None:
    if result.status != "completed":
        return
    validated = CalculatorComponent.validated_evidence(query, result.output_text, result.metadata)
    if validated is None:
        result.status = "failed"
        result.output_text = ""
        result.error_code = "invalid_deterministic_evidence"
        result.error_message = "The calculator result could not be validated against the requested operation."
        result.metadata = {}
    else:
        result.metadata = validated


def _check_retrieval_result(result: ComponentResult) -> None:
    if result.status != "completed":
        return
    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    chunks = metadata.get("retrieved_chunks")
    usable = [chunk for chunk in chunks if isinstance(chunk, dict) and isinstance(chunk.get("text"), str)
              and chunk["text"].strip()] if isinstance(chunks, list) else []
    if not usable:
        result.status = "failed"
        result.error_code = "missing_required_evidence"
        result.error_message = "No usable document excerpts were retrieved."
    result.metadata = {**metadata, "retrieved_chunks": usable}


class ExecutionManager:
    """Executes adaptive or baseline pipelines and persists full request traces."""

    def __init__(
        self,
        *,
        config: Config,
        registry: ComponentRegistry,
        repository: RequestRepository,
        classifier: ComplexityEstimator | None = None,
        router: DynamicRouter | None = None,
        confidence_evaluator: ConfidenceEvaluator | None = None,
        escalation_manager: EscalationManager | None = None,
        clock: Callable[[], float] | None = None,
        budget_policy: BudgetPolicyConfig | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.repository = repository
        self.classifier = classifier or load_classifier(config.routing_classifier_mode, config.routing_model_path)
        self.router = router or DynamicRouter(
            registry=registry,
            policy_path=config.routing_policy_path,
            complexity_high_threshold=config.complexity_high_threshold,
        )
        self.confidence_evaluator = confidence_evaluator or ConfidenceEvaluator(
            confidence_threshold=config.confidence_threshold
        )
        self.escalation_manager = escalation_manager or EscalationManager()
        self._clock = clock or time.perf_counter
        self.model_availability = ModelAvailability(
            self._clock, config.model_failure_threshold, config.model_cooldown_seconds,
            config.model_rate_limit_cooldown_seconds,
        )
        self.budget_policy = budget_policy or BudgetPolicyConfig(
            complex_primary_timeout_seconds=float(config.complex_primary_timeout_seconds),
            complex_fallback_reserve_seconds=float(config.complex_fallback_reserve_seconds),
            complex_verification_reserve_seconds=float(config.complex_verification_reserve_seconds),
            min_provider_timeout_seconds=float(config.min_provider_timeout_seconds),
        )

    def _availability_snapshot(self, tier: str) -> dict[str, Any]:
        component = self.registry.get(tier)
        provider = getattr(component, "provider", None)
        model = getattr(component, "model_name" if tier in _LLM_TIERS else "verifier_model", None)
        if provider is None or not model:
            return {"state": "untracked"}
        return {"model": model, "provider": provider.provider_name,
                **self.model_availability.snapshot(provider.provider_name, model)}

    def _has_alternative_model(
        self,
        *,
        step_name: str,
        routing: RoutingDecision,
        force_baseline: bool,
        attempted_models: set[str],
        failed_operational_models: set[str],
        budget: ExecutionBudget,
        availability_enabled: bool,
    ) -> bool:
        if force_baseline or step_name not in _LLM_TIERS:
            return False
        if not budget.can_escalate() or budget.escalations_used >= routing.max_escalations:
            return False
        candidates: list[str] = []
        for pipe in (routing.fallback_pipeline, routing.escalation_pipeline):
            for s in pipe:
                if s in _LLM_TIERS and s != step_name:
                    candidates.append(s)
        current = self.registry.get(step_name)
        for cand in candidates:
            if cand not in attempted_models and cand not in failed_operational_models and cand not in routing.unavailable_components:
                if availability_enabled and self._availability_snapshot(cand)["state"] in {"open", "probe_in_flight"}:
                    continue
                comp = self.registry.get(cand)
                if comp is not None and comp.is_available()[0] and distinct_model_components(current, comp):
                    return True
        return False

    def _component_timeout_cap(self, comp: Any) -> float:
        return float(getattr(comp, "timeout_seconds", self.config.max_execution_time_seconds))

    def _run_pipeline_attempt(
        self,
        *,
        request_id: str,
        pipeline: list[str],
        context: dict[str, Any],
        execution_order_start: int,
        budget: ExecutionBudget,
        routing: RoutingDecision,
        force_baseline: bool,
        attempt_kind: str,
        attempt_id: str,
        transition_event: dict[str, Any] | None = None,
        attempted_models: set[str],
        failed_operational_models: set[str],
    ) -> tuple[
        list[ComponentResult],
        list[ExecutionRecord],
        str,
        dict[str, Any] | None,
        str | None,
        bool,
        bool,
        OperationalFailureInfo | None,
    ]:
        results: list[ComponentResult] = []
        records: list[ExecutionRecord] = []
        candidate_answer = ""
        verifier_meta: dict[str, Any] | None = None
        used_model_tier: str | None = None
        calc_ok = False
        rag_ok = False
        operational_failure: OperationalFailureInfo | None = None
        order = execution_order_start
        is_primary_attempt = attempt_kind == "primary" and not force_baseline
        fallback_after_server_error = (
            attempt_kind == "fallback" and (transition_event or {}).get("trigger_error_code") == "server_error"
        )
        candidate_provider_endpoint = None
        for idx, step_name in enumerate(pipeline):
            if step_name in _LLM_TIERS:
                missing_tool = next(
                    (tool for tool, key, required in (
                        ("rag_pipeline", "retrieved_chunks", context["retrieval_required"] or (force_baseline and "rag_pipeline" in pipeline)),
                        ("calculator", "calculator_output", context["calculation_required"]),
                    ) if required and not context.get(key)),
                    None,
                )
                if missing_tool:
                    blocked = ComponentResult(
                        step_name, "failed", "", 0.0, cost_status="not_applicable",
                        error_code="missing_required_evidence",
                        error_message="Required tool produced no usable evidence.",
                        metadata={"pipeline_attempt_id": attempt_id, "skipped_reason": "missing_required_evidence",
                                  "required_tool": missing_tool},
                    )
                    results.append(blocked)
                    records.append(self._to_record(request_id, order, blocked))
                    break
            if budget.time_exhausted():
                timeout_res = ComponentResult(
                    component_name=step_name,
                    status="failed",
                    output_text="",
                    latency_ms=0.0,
                    cost_status="not_applicable",
                    error_message="Request execution time budget exhausted.",
                    error_code="budget_timeout",
                    metadata={
                        "retryable": False,
                        "error_code": "budget_timeout",
                        "attempt_kind": attempt_kind,
                        "provider_dispatched": False,
                    },
                )
                results.append(timeout_res)
                records.append(self._to_record(request_id, order, timeout_res))
                order += 1
                if step_name in _LLM_TIERS:
                    operational_failure = OperationalFailureInfo(
                        component_name=step_name,
                        error_code="budget_timeout",
                        error_message=timeout_res.error_message or "Execution budget exhausted.",
                        retryable=False,
                    )
                elif step_name == "verifier":
                    verifier_meta = {
                        "verification_status": "partial" if candidate_answer else "failed",
                        "issues": [],
                        "signals": {
                            "llm_verifier_completed": False,
                            "llm_verifier_skipped": "insufficient_budget",
                            "llm_verifier_error_code": "budget_timeout",
                            "verifier_budget_exhausted": True,
                        },
                    }
                break

            comp = self.registry.get(step_name)
            if comp is None:
                missing_res = ComponentResult(
                    component_name=step_name,
                    status="failed",
                    output_text="",
                    latency_ms=0.0,
                    cost_status="not_applicable",
                    error_message=f"Component '{step_name}' is not registered.",
                    error_code="missing_component",
                    metadata={"retryable": False, "error_code": "missing_component", "attempt_kind": attempt_kind},
                )
                results.append(missing_res)
                records.append(self._to_record(request_id, order, missing_res))
                order += 1
                if step_name in _LLM_TIERS:
                    failed_operational_models.add(step_name)
                    operational_failure = OperationalFailureInfo(
                        step_name, "component_unavailable", "Model not registered at dispatch.", True,
                    )
                    break
                if step_name == "verifier":
                    verifier_meta = {
                        "verification_status": "partial" if candidate_answer else "failed",
                        "issues": [],
                        "signals": {
                            "llm_verifier_completed": False,
                            "llm_verifier_skipped": "component_unavailable",
                            "llm_verifier_error_code": "missing_component",
                            "verifier_unavailable_reason": missing_res.error_message,
                        },
                    }
                continue

            if step_name in _LLM_TIERS and (
                step_name in routing.unavailable_components or not comp.is_available()[0]
            ):
                operational_failure = OperationalFailureInfo(
                    step_name, "component_unavailable", "Model unavailable before dispatch.", True,
                )
                failed_operational_models.add(step_name)
                unavailable_result = ComponentResult(
                    step_name, "failed", "", 0.0, cost_status="not_applicable",
                    error_code=operational_failure.error_code,
                    error_message=operational_failure.error_message,
                    metadata={"pipeline_attempt_id": attempt_id, "skipped_reason": "component_unavailable"},
                )
                results.append(unavailable_result)
                records.append(self._to_record(request_id, order, unavailable_result))
                break

            if step_name == "verifier":
                ver_ok, ver_reason = comp.is_available()
                if not ver_ok:
                    unavail_res = ComponentResult(
                        component_name=step_name,
                        status="failed",
                        output_text="",
                        latency_ms=0.0,
                        cost_status="not_applicable",
                        error_message=ver_reason or "Verifier component is unavailable.",
                        error_code="verifier_unavailable",
                        metadata={"retryable": False, "error_code": "verifier_unavailable", "attempt_kind": attempt_kind},
                    )
                    results.append(unavail_res)
                    records.append(self._to_record(request_id, order, unavail_res))
                    order += 1
                    verifier_meta = {
                        "verification_status": (
                            "unverified" if step_name in routing.unavailable_components else "partial"
                        ) if candidate_answer else "failed",
                        "issues": [],
                        "signals": {
                            "llm_verifier_completed": False,
                            "llm_verifier_skipped": "provider_unavailable",
                            "llm_verifier_error_code": "verifier_unavailable",
                            "verifier_unavailable_reason": unavail_res.error_message,
                        },
                    }
                    continue

            # Reuse already computed retrieval or calculation results across escalations/fallbacks
            if step_name == "rag_pipeline" and context.get("retrieved_chunks"):
                context["reused_evidence"][step_name] = context["evidence_sources"][step_name]
                continue
            if step_name == "calculator" and context.get("calculator_output"):
                context["reused_evidence"][step_name] = context["evidence_sources"][step_name]
                continue

            has_alt = self._has_alternative_model(
                step_name=step_name,
                routing=routing,
                force_baseline=force_baseline,
                attempted_models=attempted_models,
                failed_operational_models=failed_operational_models,
                budget=budget,
                availability_enabled=context["availability_enabled"],
            )
            verification_pending = "verifier" in pipeline[idx + 1 :]
            comp_cap = self._component_timeout_cap(comp)

            preserve_ver_reserve = routing.verification_required
            allocation = budget.allocate_step_timeout(
                component_name=step_name,
                component_timeout_seconds=comp_cap,
                query_type=routing.query_type,
                is_baseline=force_baseline,
                is_primary_attempt=is_primary_attempt,
                is_retry=False,
                has_alternative_model=has_alt,
                verification_pending=verification_pending,
                requires_llm_verification=routing.use_llm_verifier,
                policy=self.budget_policy,
                preserve_verification_reserve=preserve_ver_reserve,
            )

            if not allocation.sufficient_for_call:
                insufficient_res = ComponentResult(
                    component_name=step_name,
                    status="failed",
                    output_text="",
                    latency_ms=0.0,
                    cost_status="not_applicable",
                    error_message=allocation.reason,
                    error_code="budget_timeout",
                    metadata={
                        "retryable": False,
                        "error_code": "budget_timeout",
                        "attempt_kind": attempt_kind,
                        "provider_dispatched": False,
                        "remaining_seconds": allocation.remaining_seconds,
                        "allocated_timeout_seconds": allocation.timeout_seconds,
                    },
                )
                results.append(insufficient_res)
                records.append(self._to_record(request_id, order, insufficient_res))
                order += 1
                if step_name in _LLM_TIERS:
                    operational_failure = OperationalFailureInfo(
                        component_name=step_name,
                        error_code="budget_timeout",
                        error_message=allocation.reason,
                        retryable=False,
                    )
                elif step_name == "verifier":
                    verifier_meta = {
                        "verification_status": "partial" if candidate_answer else "failed",
                        "issues": [],
                        "signals": {
                            "llm_verifier_completed": False,
                            "llm_verifier_skipped": "insufficient_budget",
                            "llm_verifier_error_code": "budget_timeout",
                            "verifier_budget_exhausted": True,
                        },
                    }
                break

            step_context = dict(context)
            if step_name == "calculator":
                step_context["calculation_detection_text"] = calculation_text(context["query"])
            step_context["candidate_answer"] = candidate_answer
            step_context["timeout_seconds"] = allocation.timeout_seconds
            step_context["min_provider_timeout_seconds"] = self.budget_policy.min_provider_timeout_seconds
            step_context["alternate_gemini_endpoint"] = (
                fallback_after_server_error if step_name in _LLM_TIERS
                else step_name == "verifier" and candidate_provider_endpoint == "generate_content"
            )

            provider = getattr(comp, "provider", None)
            if context["availability_enabled"] and provider is not None:
                if step_name in _LLM_TIERS:
                    step_context["generate_model"] = partial(self.model_availability.generate, provider)
                elif step_name == "verifier":
                    step_context["generate_verifier"] = partial(self.model_availability.generate, provider)

            res = comp.execute(step_context)
            if step_name == "calculator":
                _check_calculator_result(context["query"], res)
            elif step_name == "rag_pipeline":
                _check_retrieval_result(res)
            res.metadata = dict(res.metadata or {})
            res.metadata.update(
                {
                    "attempt_number": 1,
                    "pipeline_attempt_id": attempt_id,
                    **({"invocation_id": f"{request_id}:call:{order}"}
                       if step_name not in _LLM_TIERS or res.metadata.get("provider_dispatched", True) else {}),
                    "retry_index": 0,
                    "is_retry": False,
                    "attempt_kind": attempt_kind,
                    "allocated_timeout_seconds": allocation.timeout_seconds,
                    "remaining_seconds_before_call": allocation.remaining_seconds,
                }
            )
            if transition_event is not None:
                res.metadata["transition_event"] = transition_event
            if res.error_code:
                res.metadata["error_code"] = res.error_code

            results.append(res)
            records.append(self._to_record(request_id, order, res))
            order += 1

            if (not force_baseline and res.status == "failed" and res.metadata.get("retryable") is True
                    and res.error_code not in {"invalid_credentials", "missing_credentials", "bad_request",
                                               "permission_denied", "model_cooldown"}):
                retry_allocation = partial(
                    budget.allocate_step_timeout,
                    component_name=step_name,
                    component_timeout_seconds=comp_cap,
                    query_type=routing.query_type,
                    is_baseline=force_baseline,
                    is_primary_attempt=is_primary_attempt,
                    is_retry=True,
                    has_alternative_model=has_alt,
                    verification_pending=verification_pending,
                    requires_llm_verification=routing.use_llm_verifier,
                    policy=self.budget_policy,
                    preserve_verification_reserve=preserve_ver_reserve,
                )
                original_record = records[-1]
                refusal = None
                delay = 0.0
                retry_alloc = retry_allocation()
                if not budget.can_retry():
                    refusal = "Request retry limit reached."
                elif (is_primary_attempt and res.error_code == "timeout" and routing.fallback_pipeline
                      and retry_alloc.sufficient_for_call
                      and allocation.reserved_for_fallback_seconds > retry_alloc.reserved_for_fallback_seconds):
                    # After a provider timeout, use the reserved window for the distinct fallback
                    # when retrying would consume it. The escalation policy still validates the route.
                    refusal = "Retry skipped to give the fallback model the remaining generation budget."
                elif context["availability_enabled"] and self._availability_snapshot(step_name)["state"] in {
                    "open", "probe_in_flight", "probe_ready",
                }:
                    refusal = "Model cooling down or awaiting a recovery probe."
                elif not comp.is_available()[0]:
                    refusal = "Component unavailable before retry."
                else:
                    if step_name in _LLM_TIERS:
                        maximum = max(0.0, self.config.retry_backoff_max_seconds)
                        base = max(0.0, self.config.retry_backoff_base_seconds)
                        cap = min(maximum, base * 2 ** min(budget.retries_used, 30))
                        delay = random.uniform(cap / 2, cap)
                    if not retry_alloc.sufficient_for_call:
                        refusal = retry_alloc.reason
                    elif retry_alloc.timeout_seconds < self.budget_policy.min_provider_timeout_seconds + delay:
                        refusal = "Insufficient time for retry backoff and minimum provider timeout."
                    elif delay:
                        time.sleep(delay)
                        retry_alloc = retry_allocation()
                        if not retry_alloc.sufficient_for_call:
                            refusal = retry_alloc.reason

                if refusal:
                    res.metadata["retry_refused_reason"] = refusal
                else:
                    retry_context = {
                        **step_context,
                        "timeout_seconds": retry_alloc.timeout_seconds,
                        "alternate_gemini_endpoint": (
                            res.metadata.get("provider_endpoint") != "generate_content"
                            if step_name in _LLM_TIERS and res.error_code == "server_error"
                            else step_context["alternate_gemini_endpoint"]
                        ),
                    }
                    retry_res = comp.execute(retry_context)
                    if step_name == "calculator":
                        _check_calculator_result(context["query"], retry_res)
                    elif step_name == "rag_pipeline":
                        _check_retrieval_result(retry_res)
                    retry_res.metadata = dict(retry_res.metadata or {})
                    dispatched = step_name not in _LLM_TIERS or retry_res.metadata.get("provider_dispatched", True)
                    if dispatched:
                        budget.consume_retry()
                    else:
                        res.metadata["retry_refused_reason"] = "Provider dispatch was skipped."
                    retry_res.metadata.update(
                        {
                            "attempt_number": 2,
                            "pipeline_attempt_id": attempt_id,
                            "retry_index": 1,
                            "is_retry": dispatched,
                            "retry_backoff_seconds": round(delay, 4),
                            "attempt_kind": attempt_kind,
                            "allocated_timeout_seconds": retry_alloc.timeout_seconds,
                            "remaining_seconds_before_call": retry_alloc.remaining_seconds,
                        }
                    )
                    if dispatched:
                        retry_res.metadata["invocation_id"] = f"{request_id}:call:{order}"
                    if transition_event is not None:
                        retry_res.metadata["transition_event"] = transition_event
                    results.append(retry_res)
                    records.append(self._to_record(request_id, order, retry_res))
                    order += 1
                original_record.metadata_json = self._to_record(request_id, original_record.execution_order, res).metadata_json
                if not refusal:
                    res = retry_res

            if step_name == "calculator" and res.status == "completed":
                calc_ok = True
                context["calculator_output"] = res.output_text
                context["calculator_metadata"] = res.metadata
                context["evidence_sources"][step_name] = res.metadata["invocation_id"]
                if context["calculator_can_answer"] and not candidate_answer:
                    candidate_answer = res.output_text
            elif step_name == "rag_pipeline" and res.status == "completed":
                rag_ok = True
                context["retrieved_chunks"] = res.metadata["retrieved_chunks"]
                context["evidence_sources"][step_name] = res.metadata["invocation_id"]
            elif step_name in _LLM_TIERS:
                attempted_models.add(step_name)
                if res.status == "completed" and (res.output_text or "").strip():
                    candidate_answer = res.output_text.strip()
                    used_model_tier = step_name
                    candidate_provider_endpoint = res.metadata.get("provider_endpoint")
                    operational_failure = None
                else:
                    failed_operational_models.add(step_name)
                    err_code = res.error_code or str(res.metadata.get("error_code") or "provider_error")
                    operational_failure = OperationalFailureInfo(
                        component_name=step_name,
                        error_code=err_code,
                        error_message=res.error_message or "Model component failed.",
                        retryable=bool(res.metadata.get("retryable", False)),
                        is_timeout=err_code == "timeout",
                    )
                    # If no candidate answer exists yet, skip verifier on empty output so fallback can proceed promptly
                    if not candidate_answer:
                        break
            elif step_name == "verifier":
                if res.status == "completed":
                    verifier_meta = dict(res.metadata or {})
                else:
                    existing_meta = dict(res.metadata or {})
                    signals = existing_meta.get("signals")
                    existing_sigs = dict(signals) if isinstance(signals, dict) else {}
                    issues = existing_meta.get("issues")
                    err_code = res.error_code or str(existing_meta.get("error_code") or "verifier_error")
                    err_msg = res.error_message or "Verification component failed operationally."
                    existing_sigs["llm_verifier_completed"] = False
                    existing_sigs.setdefault("llm_verifier_error", err_msg)
                    existing_sigs.setdefault("llm_verifier_error_code", err_code)
                    existing_sigs["verifier_component_failed"] = True
                    verifier_meta = {
                        "verification_status": str(existing_meta.get("verification_status") or ("partial" if candidate_answer else "failed")),
                        "issues": list(issues) if isinstance(issues, (list, tuple)) else [],
                        "signals": existing_sigs,
                    }

        return (
            results,
            records,
            candidate_answer,
            verifier_meta,
            used_model_tier,
            calc_ok,
            rag_ok,
            operational_failure,
        )

    def _to_record(self, request_id: str, order: int, res: ComponentResult) -> ExecutionRecord:
        meta = {
            key: value for key, value in (res.metadata or {}).items()
            if key not in {"retrieved_chunks", "issues"}
        }
        if isinstance(meta.get("signals"), dict):
            meta["signals"] = {
                key: value for key, value in meta["signals"].items()
                if value is None or type(value) is bool
                or (type(value) is int and value.bit_length() <= 64)
                or (type(value) is float and math.isfinite(value))
            }
        if res.error_code and "error_code" not in meta:
            meta["error_code"] = res.error_code
        error_message = None
        if res.error_message:
            error_message = (
                f"{res.component_name} was not called. {res.error_message}"
                if res.error_code == "budget_timeout"
                else f"{res.component_name} reported {res.error_code or 'an error'}."
            )
        return ExecutionRecord(
            id=str(uuid.uuid4()),
            request_id=request_id,
            component_name=res.component_name,
            execution_order=order,
            provider=res.provider,
            model_name=res.model_name,
            latency_ms=res.latency_ms,
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
            estimated_cost=res.estimated_cost,
            cost_status=res.cost_status,
            status=res.status,
            error_message=error_message,
            metadata_json=json.dumps(diagnostic_json(meta), allow_nan=False),
        )

    def execute_query(
        self,
        *,
        query: str,
        attachments: list[dict[str, Any]] | None = None,
        force_baseline: bool = False,
        persist: bool = True,
        allow_adaptation: bool = True,
    ) -> dict[str, Any]:
        """Run the complete NeuroRoute pipeline for a validated query."""
        t_start = self._clock()
        request_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        attachments = attachments or []

        budget = ExecutionBudget(
            max_retries=self.config.max_retries,
            max_escalations=self.config.max_escalations,
            max_execution_time_seconds=float(self.config.max_execution_time_seconds),
            started_at=t_start,
            clock=self._clock,
        )

        classification_start = self._clock()
        classification: ClassificationResult = self.classifier.estimate(query, attachments)
        classification_ms = round(max(0.0, (self._clock() - classification_start) * 1000), 3)
        routing: RoutingDecision = self.router.route(
            classification,
            has_attachments=len(attachments) > 0,
            force_baseline=force_baseline,
        )

        context: dict[str, Any] = {
            "request_id": request_id,
            "availability_enabled": allow_adaptation and not force_baseline,
            "query": query,
            "attachments": attachments,
            "use_llm_verifier": routing.use_llm_verifier,
            "calculation_required": classification.requires_calculation and not force_baseline,
            "retrieval_required": classification.requires_retrieval and not force_baseline,
            "evidence_sources": {},
            "calculator_can_answer": (
                classification.query_type == "CALCULATION"
                and not classification.requires_retrieval
                and not classification.features.get("requires_non_calculation_answer")
                and not routing.use_llm_verifier
            ),
            "calculation_working_requested": bool(classification.features.get("calculation_working_requested")),
        }

        all_records: list[ExecutionRecord] = []
        escalation_history: list[dict[str, Any]] = []
        current_pipeline = list(routing.pipeline)
        availability_checks: list[dict[str, Any]] = []

        def target_available(tier: str, *, check_verifier: bool) -> bool:
            state = self._availability_snapshot(tier)
            allowed = state["state"] not in {"open", "probe_in_flight"}
            availability_checks.append({"target": tier, "eligible": allowed, **state})
            if allowed and check_verifier:
                verifier = self.registry.get("verifier")
                state = self._availability_snapshot("verifier")
                allowed = verifier is not None and verifier.is_available()[0] and (
                    not routing.use_llm_verifier or state["state"] not in {"open", "probe_in_flight"}
                )
                availability_checks.append({"target": "verifier", "eligible": allowed, **state})
            return allowed


        if not current_pipeline:
            total_ms = round(max(0.0, (self._clock() - t_start) * 1000.0), 2)
            default_error = "No executable components are available for this request."
            if not self.config.gemini_api_key.strip():
                default_error = "The model provider is not configured and no local component can answer this request."
            route_error = routing.resource_error or "route_unavailable"
            err_msg = {
                "missing_attachment": "Attach the source document to complete this request.",
                "retrieval_unavailable": "The required document retrieval component is unavailable.",
                "calculator_unavailable": "The required calculator is unavailable.",
                "missing_required_evidence": "Supply the numerical operands in the query. The calculator cannot consume values from retrieved documents.",
                "missing_calculation_inputs": "Supply the numerical inputs and operation. For interest, provide the principal, rate, duration and any compounding schedule.",
                "baseline_unavailable": "The configured advanced baseline model is unavailable.",
            }.get(route_error, default_error)
            early_details = {
                "final_error": {"code": route_error, "category": "routing", "message": err_msg, "component": None},
                "execution_warnings": [],
                "uncertainty": None,
                "assessment": None,
                "terminal_decision": {"reason_code": route_error, "category": "routing", "reason": err_msg},
                "attempt_trace": [],
                "cost_complete": False,
                "unknown_cost_calls": 0,
                "routing": {**routing.to_dict(), "classification": classification.to_dict(),
                            "classification_latency_ms": classification_ms},
            }
            req_rec = RequestRecord(
                id=request_id,
                query=query,
                query_type=classification.query_type,
                complexity_score=classification.complexity_score,
                routing_explanation=routing.explanation,
                attachments_json=json.dumps([a.get("filename", "doc") for a in attachments]),
                created_at=created_at,
                status="failed",
                error_message=err_msg,
            )
            resp_rec = ResponseRecord(
                id=str(uuid.uuid4()),
                request_id=request_id,
                final_answer="",
                confidence_score=0.0,
                confidence_method="execution_unavailable",
                confidence_explanation=err_msg,
                verification_status="failed",
                escalation_count=0,
                retry_count=0,
                total_latency_ms=total_ms,
                total_cost=None,
                route_json="[]",
                details_json=json.dumps(early_details, allow_nan=False),
            )
            if persist:
                self.repository.save_request_trace(req_rec, [], resp_rec)
            return {
                "request_id": request_id,
                "status": "failed",
                "error": err_msg,
                **early_details,
                "answer": "",
                "query_type": classification.query_type,
                "complexity_score": classification.complexity_score,
                "routing_explanation": routing.explanation,
                "route": [],
                "confidence": 0.0,
                "confidence_method": "execution_unavailable",
                "confidence_explanation": err_msg,
                "verification": "failed",
                "escalation_count": 0,
                "escalation_history": [],
                "candidate_selection": {
                    "selected_candidate_id": None,
                    "selected_attempt_number": None,
                    "selected_model_tier": None,
                    "selected_verification_status": "failed",
                    "selected_confidence_score": 0.0,
                    "selection_policy": CandidateSelector.SELECTION_POLICY,
                    "candidates": [],
                },
                "latency_ms": total_ms,
                "estimated_cost": None,
                "executions": [],
            }

        selector = CandidateSelector(
            query_type=classification.query_type
        )
        last_failed_assessment = ConfidenceAssessment(
            confidence_score=0.0,
            confidence_method="none",
            verification_status="failed",
            should_escalate=False,
            explanation="Execution did not produce an answer.",
        )

        attempted_models: set[str] = set()
        failed_operational_models: set[str] = set()
        corrective_retries_used = 0
        attempt_kind = "baseline" if force_baseline else "primary"
        transition_event: dict[str, Any] | None = None
        attempt_number = 0
        deterministic_candidate: ExecutionCandidate | None = None
        rejected_incorrect = False
        attempt_trace: list[dict[str, Any]] = []
        terminal_decision = {
            "reason_code": "baseline_finished", "category": "baseline",
            "reason": "The fixed baseline finished its configured pipeline.",
        }

        while True:
            attempt_number += 1
            attempt_id = f"{request_id}:attempt:{attempt_number}"
            context["reused_evidence"] = {}
            (
                _step_results,
                step_records,
                candidate_answer,
                verifier_meta,
                used_model_tier,
                calc_ok,
                rag_ok,
                operational_failure,
            ) = self._run_pipeline_attempt(
                request_id=request_id,
                pipeline=current_pipeline,
                context=context,
                execution_order_start=len(all_records) + 1,
                budget=budget,
                routing=routing,
                force_baseline=force_baseline,
                attempt_kind=attempt_kind,
                attempt_id=attempt_id,
                transition_event=transition_event,
                attempted_models=attempted_models,
                failed_operational_models=failed_operational_models,
            )
            all_records.extend(step_records)
            dispatched = [record.component_name for record in step_records
                          if json.loads(record.metadata_json or "{}").get("invocation_id")]
            attempt_trace.append({
                "attempt_id": attempt_id, "attempt_number": attempt_number,
                "kind": attempt_kind, "planned_steps": list(current_pipeline),
                "execution_orders": [record.execution_order for record in step_records],
                "reused_evidence": context["reused_evidence"],
                "remaining_seconds": budget.remaining_seconds(),
                "transition": transition_event,
                "dispatched_steps": dispatched,
            })

            attempt_answer = (candidate_answer or "").strip()
            calc_output_text = str(context.get("calculator_output") or "").strip()
            calc_confirmed = bool(calc_output_text and attempt_answer == calc_output_text)
            if attempt_answer and used_model_tier and calc_output_text:
                # The deterministic check remains available even if the verifier
                # component could not run. Do not turn that outage into a pass.
                signals = (verifier_meta or {}).get("signals")
                if not isinstance(signals, dict) or type(signals.get("math_match")) is not bool:
                    match, ambiguous, issues, _ = _validate_numeric_answer(
                        query=query, answer=attempt_answer, calc_meta=context["calculator_metadata"],
                    )
                    if not match or ambiguous:
                        verifier_meta = {
                            **(verifier_meta or {}),
                            "issues": issues,
                            "signals": {**(signals if isinstance(signals, dict) else {}),
                                        "math_match": match, "math_conclusion_ambiguous": ambiguous},
                        }
            if deterministic_candidate is None and context["calculator_can_answer"] and calc_output_text:
                deterministic_assessment = self.confidence_evaluator.evaluate(
                    query_type=classification.query_type, answer=calc_output_text,
                    verifier_metadata=None, used_model_tier=None,
                    calculator_succeeded=True, calculator_answer_confirmed=True,
                    verification_required=routing.verification_required, calculation_required=True,
                )
                deterministic_candidate = ExecutionCandidate(
                    candidate_id="deterministic-calculator", attempt_number=attempt_number,
                    attempt_kind="deterministic_recovery", answer=calc_output_text,
                    assessment=deterministic_assessment, model_tier="calculator",
                    verification_status=deterministic_assessment.verification_status, usable=True,
                    supporting_evidence={
                        "has_calculator_output": True, "calculator_answer_confirmed": True,
                        "source_invocation_id": context["evidence_sources"]["calculator"],
                    },
                    query_type=classification.query_type,
                )
            assessment = self.confidence_evaluator.evaluate(
                query_type=classification.query_type,
                answer=attempt_answer,
                verifier_metadata=verifier_meta,
                used_model_tier=used_model_tier,
                calculator_succeeded=calc_ok or bool(context.get("calculator_output")),
                calculator_answer_confirmed=calc_confirmed,
                rag_succeeded=rag_ok or bool(context.get("retrieved_chunks")),
                verification_required=routing.verification_required,
                calculation_required=classification.requires_calculation and not force_baseline,
                retrieval_required=classification.requires_retrieval and not force_baseline,
            )

            sigs = assessment.signals or {}
            known_incorrect = bool(attempt_answer) and (
                sigs.get("math_match") is False
                or (assessment.has_answer_quality_defect and sigs.get("llm_verifier_completed") is True
                    and sigs.get("llm_verifier_passed") is False)
                or (attempt_kind == "fallback" and assessment.has_answer_quality_defect)
            )
            missing_capability = (
                (context["calculation_required"] and not context.get("calculator_output"))
                or (context["retrieval_required"] and not context.get("retrieved_chunks"))
            )
            fallback_unverified = (
                bool(attempt_answer) and attempt_kind == "fallback" and routing.verification_required
                and assessment.verification_status != "passed"
            )
            rejected_incorrect |= bool(attempt_answer and known_incorrect)
            cand_id = f"cand-{attempt_number}"
            cand_tier = used_model_tier or ("calculator" if calc_confirmed else None)
            supporting_evidence: dict[str, Any] = {
                "has_calculator_output": bool(context.get("calculator_output")),
                "calculator_answer_confirmed": calc_confirmed,
                "has_retrieved_chunks": bool(context.get("retrieved_chunks")),
                "execution_orders": [r.execution_order for r in step_records],
                "calculation_required": context["calculation_required"],
                "retrieval_required": context["retrieval_required"],
                "source_invocation_id": context["evidence_sources"].get("calculator") if calc_confirmed else None,
                "ineligibility_reason": ("known_incorrect" if known_incorrect else
                                         "missing_required_evidence" if missing_capability else
                                         "fallback_verification_incomplete" if fallback_unverified else None),
            }
            for sig_key in (
                "math_match",
                "evidence_overlap_ratio",
                "top_retrieval_score",
                "query_term_coverage",
                "llm_verifier_passed",
                "llm_verifier_completed",
            ):
                if sig_key in sigs:
                    supporting_evidence[sig_key] = sigs[sig_key]

            attempt_candidate = ExecutionCandidate(
                candidate_id=cand_id,
                attempt_number=attempt_number,
                attempt_kind=attempt_kind,
                answer=attempt_answer,
                assessment=assessment,
                model_tier=cand_tier,
                verification_status=assessment.verification_status if attempt_answer else "failed",
                usable=bool(attempt_answer and not known_incorrect and not missing_capability and not fallback_unverified),
                supporting_evidence=supporting_evidence,
                query_type=classification.query_type,
            )
            selector.evaluate_candidate(attempt_candidate)
            if not attempt_candidate.usable:
                last_failed_assessment = assessment

            tool_failed = any(
                result.status == "failed" and result.component_name in {"calculator", "rag_pipeline"}
                for result in _step_results
            )
            tool_blocked_generation = bool(_step_results and _step_results[-1].error_code == "missing_required_evidence")
            if (not attempt_answer and tool_failed) or tool_blocked_generation:
                calculation_failure = next(
                    (result.error_code for result in _step_results if result.component_name == "calculator"
                     and result.status == "failed"), None,
                )
                code = calculation_failure if calculation_failure not in {None, "parse_error"} else "missing_required_evidence"
                terminal_decision = {
                    "reason_code": code, "category": "required_resource",
                    "reason": "A required tool did not produce usable evidence.",
                }
                break

            if force_baseline or not allow_adaptation:
                if not force_baseline:
                    terminal_decision = {
                        "reason_code": "fixed_benchmark_route", "category": "benchmark",
                        "reason": "Adaptive escalation was disabled for this benchmark variant.",
                    }
                break

            esc = self.escalation_manager.decide(
                assessment=assessment,
                routing=routing,
                current_pipeline=current_pipeline,
                budget=budget,
                attempt_failure=operational_failure,
                attempted_models=attempted_models,
                failed_operational_models=failed_operational_models,
                corrective_retries_used=corrective_retries_used,
                max_corrective_retries=routing.max_corrective_attempts,
                min_provider_timeout_seconds=self.budget_policy.min_provider_timeout_seconds,
                registry=self.registry,
                budget_policy=self.budget_policy,
                has_usable_candidate=(selector.best is not None),
                has_calculator_output=bool(context.get("calculator_output")),
                has_retrieved_chunks=bool(context.get("retrieved_chunks")),
                target_available=partial(
                    target_available, check_verifier=bool(operational_failure and routing.verification_required),
                ),
            )
            if not esc.should_escalate:
                terminal_decision = {
                    "reason_code": esc.decision_reason_code,
                    "category": esc.failure_category,
                    "reason": esc.reason,
                }
                break

            budget.consume_escalation()
            if esc.decision_type == "corrective_escalation":
                corrective_retries_used += 1

            escalation_event = {
                "attempt": budget.escalations_used,
                "decision_type": esc.decision_type,
                "decision_reason_code": esc.decision_reason_code,
                "failure_category": esc.failure_category,
                "trigger_error_code": esc.trigger_error_code,
                "from_pipeline": list(current_pipeline),
                "to_pipeline": list(esc.next_pipeline),
                "reason": esc.reason,
            }
            escalation_history.append(escalation_event)
            context["escalation_category"] = esc.failure_category
            if esc.failure_category == "answer_quality":
                # Bind corrective feedback strictly to the triggering attempt's normalized assessment
                corr_ctx = build_correction_context(
                    previous_candidate_id=attempt_candidate.candidate_id,
                    previous_answer=attempt_candidate.answer,
                    verification_status=assessment.verification_status,
                    confidence_score=assessment.confidence_score,
                    verifier_metadata=verifier_meta,
                    assessment=assessment,
                )
                context["correction_context"] = corr_ctx.to_dict()
                if corr_ctx.verification_issues:
                    context["escalation_reason"] = " ".join(corr_ctx.verification_issues)
                elif corr_ctx.correction_category == "incomplete_verification":
                    context["escalation_reason"] = (
                        "Required verification could not confirm completeness; address all parts of the request clearly."
                    )
                else:
                    context["escalation_reason"] = (
                        "Ensure the response completely and accurately addresses every part of the user's request."
                    )
            else:
                # Clear any stale corrective feedback before operational fallback
                context.pop("correction_context", None)
                context.pop("escalation_reason", None)
            attempt_kind = esc.decision_type
            transition_event = escalation_event
            current_pipeline = list(esc.next_pipeline)

        if selector.best is None and deterministic_candidate is not None:
            selector.evaluate_candidate(deterministic_candidate)
            terminal_decision = {
                "reason_code": "deterministic_recovery", "category": "recovered",
                "reason": "Returned the independently validated calculator result after model recovery did not yield an eligible answer.",
                "previous_reason_code": terminal_decision["reason_code"],
            }
        elif selector.best is None and rejected_incorrect:
            terminal_decision = {
                "reason_code": "no_correct_answer", "category": "answer_quality",
                "reason": "Available answers failed a correctness check.",
                "previous_reason_code": terminal_decision["reason_code"],
            }
        elif selector.best is None and terminal_decision["category"] in {"none", "baseline", "benchmark"}:
            terminal_decision = {
                "reason_code": "no_eligible_answer", "category": "execution",
                "reason": "The execution did not produce a candidate that could fulfill the request.",
            }
        selection_summary = selector.finalize()
        selected_candidate = selector.best
        best_answer = selected_candidate.answer if selected_candidate is not None else ""
        best_assessment = selected_candidate.assessment if selected_candidate is not None else last_failed_assessment
        working = None
        if best_answer and context["calculation_working_requested"] and not force_baseline:
            working = render_calculation_working(context.get("calculator_metadata") or {})
            if working:
                best_answer += f"\n\nCalculation working\n{working}"
            else:
                best_answer += "\n\nRequested working could not be established from validated calculation evidence."
        fulfillment = {
            "status": ("failed" if not best_answer else "partial" if context["calculation_working_requested"] and not working
                       else "complete" if selected_candidate.model_tier == "calculator" else "not_independently_assessed"),
            "calculation_working": ("provided" if working else "missing" if context["calculation_working_requested"] else "not_requested"),
        }

        if all_records:
            last_meta = json.loads(all_records[-1].metadata_json or "{}")
            last_meta["candidate_selection"] = selection_summary
            all_records[-1].metadata_json = json.dumps(last_meta, default=str)

        # Determine final status & honest uncertainty handling
        failed_errors = [
            {"component": record.component_name,
             "code": json.loads(record.metadata_json or "{}").get("error_code") or "component_failed",
             "execution_order": record.execution_order}
            for record in all_records if record.status == "failed"
        ]
        final_error = None
        if not best_answer:
            final_status = "failed"
            last_failure = next((failure for failure in reversed(failed_errors)
                                 if failure["component"] != "verifier"), {})
            error_summary = {
                "invalid_deterministic_evidence": "The calculator result could not be validated.",
                "unsupported_multiple_operations": "Submit each calculation separately.",
                "ambiguous_calculation_inputs": "Supply one unambiguous set of calculation inputs.",
                "missing_calculation_inputs": "Supply all required numerical inputs.",
                "unsupported_calculation_domain": "The numerical inputs are outside the supported calculation domain.",
                "no_correct_answer": "Available answers failed a correctness check. No eligible answer could be returned.",
                "missing_required_evidence": "A required calculator or document result was unavailable. Check the inputs and attachments.",
                "budget_exhausted": "The request ran out of execution time before an eligible answer could be returned.",
            }.get(terminal_decision["reason_code"], "Execution did not produce a usable answer.")
            if last_failure.get("code") in {"missing_credentials", "invalid_credentials", "permission_denied"}:
                error_summary = "The provider rejected or could not find usable credentials. Check the API key and model access."
            elif last_failure.get("code") == "not_found":
                error_summary = "The configured provider could not find this model. Check the model identifier and account access."
            elif last_failure.get("code") == "timeout":
                error_summary = "A model timed out before an eligible answer could be returned."
            elif last_failure.get("code") == "budget_timeout" and operational_failure:
                error_summary = f"{operational_failure.component_name} was not called. {operational_failure.error_message}"
            elif last_failure.get("code") == "server_error" and terminal_decision["category"] not in {
                "required_resource", "answer_quality", "budget_exhausted",
            }:
                error_summary = "The model provider returned a server error. Try again shortly."
            final_error = {
                "code": (terminal_decision["reason_code"] if terminal_decision["category"] in {"required_resource", "answer_quality"}
                         else last_failure.get("code", terminal_decision["reason_code"])),
                "category": terminal_decision["category"], "message": error_summary,
                "component": last_failure.get("component"),
            }
            final_answer = (
                "Unable to complete the request reliably. "
                f"Reason: {error_summary}"
            )
        else:
            final_status = "completed"
            error_summary = None
            if routing.verification_required and best_assessment.verification_status in {"failed", "partial", "unverified"}:
                final_answer = (
                    f"{best_answer}\n\n"
                    f"[Uncertainty Notice: Verification status is '{best_assessment.verification_status}' "
                    f"(confidence={best_assessment.confidence_score:.2f}); full reliability could not be confirmed.]"
                )
            else:
                final_answer = best_answer

        # Aggregate route, tokens, and known cost strictly from actual recorded attempts
        executed_route = [r.component_name for r in all_records if r.status == "completed"]
        known_costs = [r.estimated_cost for r in all_records if r.estimated_cost is not None]
        known_in_tokens = [r.input_tokens for r in all_records if r.input_tokens is not None]
        known_out_tokens = [r.output_tokens for r in all_records if r.output_tokens is not None]
        total_input_tokens = sum(known_in_tokens) if known_in_tokens else None
        total_output_tokens = sum(known_out_tokens) if known_out_tokens else None
        unknown_cost_calls = sum(
            record.estimated_cost is None and record.cost_status != "not_applicable"
            and metadata.get("provider_dispatched", bool(metadata.get("invocation_id")))
            for record in all_records
            for metadata in [json.loads(record.metadata_json or "{}")]
        )
        total_cost = round(sum(known_costs), 8) if known_costs else (None if unknown_cost_calls else 0.0)
        public_assessment = {
            "verification_status": best_assessment.verification_status,
            "verification_completeness": best_assessment.verification_completeness,
            "reason_codes": best_assessment.assessment_reason_codes,
            "limitations": best_assessment.confidence_limitations,
            "confidence_score": round(best_assessment.confidence_score, 3),
            "confidence_method": best_assessment.confidence_method,
            "has_answer_quality_defect": best_assessment.has_answer_quality_defect,
            "verification_unavailable": best_assessment.verification_unavailable,
            "evidence": {
                "calculator": bool(selected_candidate and selected_candidate.supporting_evidence.get("has_calculator_output")),
                "retrieval": bool(selected_candidate and selected_candidate.supporting_evidence.get("has_retrieved_chunks")),
            },
        }
        result_details = {
            "fulfillment": fulfillment,
            "execution_warnings": failed_errors if best_answer else [],
            "final_error": final_error,
            "uncertainty": {
                "status": best_assessment.verification_status,
                "reason_codes": public_assessment["reason_codes"],
                "limitations": public_assessment["limitations"],
            } if best_answer and best_assessment.verification_status != "passed" else None,
            "assessment": public_assessment if best_answer else None,
            "terminal_decision": terminal_decision,
            "attempt_trace": attempt_trace,
            "availability_policy": "adaptive" if context["availability_enabled"] else "fixed_route",
            "availability_checks": availability_checks,
            "cost_complete": not unknown_cost_calls and total_cost is not None,
            "unknown_cost_calls": unknown_cost_calls,
            "selected_candidate_id": selection_summary["selected_candidate_id"],
            "candidate_selection": selection_summary,
            "escalation_history": escalation_history,
            "routing": {**routing.to_dict(), "classification": classification.to_dict(),
                        "classification_latency_ms": classification_ms},
        }
        total_ms = round(max(0.0, (self._clock() - t_start) * 1000.0), 2)

        req_rec = RequestRecord(
            id=request_id,
            query=query,
            query_type=classification.query_type,
            complexity_score=classification.complexity_score,
            routing_explanation=routing.explanation,
            attachments_json=json.dumps([a.get("filename", "doc") for a in attachments]),
            created_at=created_at,
            status=final_status,
            error_message=error_summary,
        )
        resp_rec = ResponseRecord(
            id=str(uuid.uuid4()),
            request_id=request_id,
            final_answer=final_answer,
            confidence_score=best_assessment.confidence_score,
            confidence_method=best_assessment.confidence_method,
            confidence_explanation=best_assessment.explanation,
            verification_status=best_assessment.verification_status,
            escalation_count=budget.escalations_used,
            retry_count=budget.retries_used,
            total_latency_ms=total_ms,
            total_cost=total_cost,
            route_json=json.dumps(executed_route),
            details_json=json.dumps(result_details, allow_nan=False),
        )

        if persist:
            self.repository.save_request_trace(req_rec, all_records, resp_rec)

        serialized_executions = []
        for r in all_records:
            meta = json.loads(r.metadata_json or "{}")
            serialized_executions.append(
                {
                    "component_name": r.component_name,
                    "execution_order": r.execution_order,
                    "provider": r.provider,
                    "model_name": r.model_name,
                    "latency_ms": r.latency_ms,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "estimated_cost": r.estimated_cost,
                    "cost_status": r.cost_status,
                    "status": r.status,
                    "error_code": meta.get("error_code"),
                    "error_message": r.error_message,
                    "metadata": meta,
                }
            )

        return {
            **result_details,
            "request_id": request_id,
            "status": final_status,
            "error": error_summary,
            "answer": final_answer,
            "query_type": classification.query_type,
            "complexity_score": classification.complexity_score,
            "routing_explanation": routing.explanation,
            "route": executed_route,
            "planned_route": routing.pipeline,
            "confidence": round(best_assessment.confidence_score, 3),
            "confidence_method": best_assessment.confidence_method,
            "confidence_explanation": best_assessment.explanation,
            "verification": best_assessment.verification_status,
            "escalation_count": budget.escalations_used,
            "retry_count": budget.retries_used,
            "escalation_history": escalation_history,
            "candidate_selection": selection_summary,
            "latency_ms": total_ms,
            "estimated_cost": total_cost,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "executions": serialized_executions,
        }
