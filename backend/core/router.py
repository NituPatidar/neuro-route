"""Dynamic routing engine selecting execution graphs from query requirements and component health."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml

from backend.components.registry import ComponentRegistry
from backend.core.classifier import QUERY_CATEGORIES, ClassificationResult

_MODELS = {"fast_llm", "advanced_llm"}
_TOOLS = {"calculator", "rag_pipeline"}
_PIPELINES = ("preferred_pipeline", "escalation_pipeline", "fallback_pipeline")


def distinct_model_components(first, second) -> bool:
    if first is None or second is None:
        return False
    a, b = first.capabilities(), second.capabilities()
    return (a.provider, a.model_name) != (b.provider, b.model_name)


@dataclass
class RoutingDecision:
    query_type: str
    pipeline: list[str]
    escalation_pipeline: list[str]
    max_escalations: int
    verification_required: bool
    use_llm_verifier: bool
    explanation: str
    unavailable_components: dict[str, str] = field(default_factory=dict)
    fallback_pipeline: list[str] = field(default_factory=list)
    max_corrective_attempts: int = 1
    requested_pipeline: list[str] = field(default_factory=list)
    resource_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_type": self.query_type,
            "pipeline": self.pipeline,
            "escalation_pipeline": self.escalation_pipeline,
            "fallback_pipeline": self.fallback_pipeline,
            "max_escalations": self.max_escalations,
            "verification_required": self.verification_required,
            "use_llm_verifier": self.use_llm_verifier,
            "explanation": self.explanation,
            "unavailable_components": self.unavailable_components,
            "requested_pipeline": self.requested_pipeline,
            "max_corrective_attempts": self.max_corrective_attempts,
            "resource_error": self.resource_error,
        }


class DynamicRouter:
    """Selects optimal execution pathways based on complexity, requirements, and component state."""

    def __init__(
        self,
        registry: ComponentRegistry,
        policy_path: Path | None = None,
        complexity_high_threshold: float = 0.65,
    ) -> None:
        self.registry = registry
        self.policy_path = policy_path
        self.complexity_high_threshold = complexity_high_threshold
        self.policy = self._load_policy()

    def _load_policy(self) -> dict[str, Any]:
        if self.policy_path and self.policy_path.exists():
            with self.policy_path.open("r", encoding="utf-8") as fh:
                try:
                    data = yaml.safe_load(fh)
                except yaml.YAMLError as exc:
                    raise ValueError("Invalid routing policy YAML.") from exc
            if not isinstance(data, dict) or set(data) != {"routing"} or not isinstance(data["routing"], dict):
                raise ValueError("Routing policy requires a routing mapping.")
            for category, entry in data["routing"].items():
                if category not in QUERY_CATEGORIES or not isinstance(entry, dict):
                    raise ValueError(f"Invalid routing category or entry: {category}.")
                for name, value in entry.items():
                    valid = False
                    if name in _PIPELINES and isinstance(value, list):
                        valid = all(isinstance(step, str) and step in _MODELS | _TOOLS | {"verifier"} for step in value)
                        if valid:
                            order = [0 if step in _TOOLS else 1 if step in _MODELS else 2 for step in value]
                            valid = len(set(value)) == len(value) and order == sorted(order) and order.count(1) <= 1
                    elif name in {"max_escalations", "max_corrective_attempts"}:
                        valid = type(value) is int and value >= 0 and (name != "max_corrective_attempts" or value <= 1)
                    elif name == "verification_required":
                        valid = type(value) is bool
                    elif name == "verification_strategy":
                        valid = value in ("none", "deterministic", "llm-assisted")
                    if not valid:
                        raise ValueError(f"Invalid routing policy field {category}.{name}.")
                if entry.get("verification_required") and entry.get("verification_strategy") == "none":
                    raise ValueError(f"Inconsistent verification policy for {category}.")
            return data["routing"]
        return {}

    def _is_available(self, component_name: str, unavailable: dict[str, str]) -> bool:
        comp = self.registry.get(component_name)
        if comp is None:
            unavailable[component_name] = "Component is not registered."
            return False
        ok, reason = comp.is_available()
        if not ok:
            unavailable[component_name] = reason or "Unavailable"
        return ok

    def route(
        self,
        classification: ClassificationResult,
        *,
        has_attachments: bool = False,
        force_baseline: bool = False,
    ) -> RoutingDecision:
        unavailable: dict[str, str] = {}
        fast_ok = self._is_available("fast_llm", unavailable)
        adv_ok = self._is_available("advanced_llm", unavailable)
        calc_ok = self._is_available("calculator", unavailable)
        rag_ok = self._is_available("rag_pipeline", unavailable)
        verifier_ok = self._is_available("verifier", unavailable)

        resource_error = None
        if classification.requires_retrieval and not has_attachments:
            resource_error = "missing_attachment"
        elif (classification.requires_retrieval or (force_baseline and has_attachments)) and not rag_ok:
            resource_error = "retrieval_unavailable"
        elif not force_baseline and classification.requires_calculation and not calc_ok:
            resource_error = "calculator_unavailable"
        elif not force_baseline and classification.features.get("calculation_inputs_source") == "retrieval":
            resource_error = "missing_required_evidence"
        elif not force_baseline and classification.features.get("calculation_inputs_source") == "unspecified":
            resource_error = "missing_calculation_inputs"
        if resource_error:
            return RoutingDecision(
                classification.query_type, [], [], 0, True, False,
                "A required source or tool is unavailable.", unavailable,
                resource_error=resource_error,
            )

        if force_baseline:
            pipeline: list[str] = []
            if has_attachments and rag_ok:
                pipeline.append("rag_pipeline")
            if adv_ok:
                pipeline.append("advanced_llm")
            else:
                pipeline.clear()
            return RoutingDecision(
                query_type=classification.query_type,
                pipeline=pipeline,
                escalation_pipeline=[],
                fallback_pipeline=[],
                max_escalations=0,
                verification_required=False,
                use_llm_verifier=False,
                explanation="Fixed baseline pathway selected: routes directly through the configured capable LLM.",
                unavailable_components=unavailable,
                resource_error=None if adv_ok else "baseline_unavailable",
            )

        policy_entry = self.policy.get(classification.query_type, {})
        max_escalations = int(policy_entry.get("max_escalations", 1))
        reasons: list[str] = []
        pipeline = []
        escalation_pipeline: list[str] = []

        # 1. Retrieval step if document dependency exists and attachments are present
        if classification.requires_retrieval and has_attachments and rag_ok:
            pipeline.append("rag_pipeline")
            reasons.append(
                "Document retrieval was selected because the request includes document attachments and requires source-grounded context"
            )
        elif classification.requires_retrieval and not has_attachments:
            reasons.append(
                "Document references were detected without uploaded files; proceeding without local RAG retrieval"
            )

        # 2. Calculation step if math or financial computation is required
        if classification.requires_calculation and calc_ok:
            pipeline.append("calculator")
            reasons.append(
                "The deterministic Python calculator was selected to compute exact mathematical values"
            )

        # 3. Primary LLM tier selection based on complexity and component availability
        high_complexity = (
            classification.complexity_score >= self.complexity_high_threshold
            or classification.query_type == "COMPLEX_REASONING"
        )
        requested_pipeline = list(policy_entry.get("preferred_pipeline", []))
        preferred_model = next((step for step in requested_pipeline if step in _MODELS), None)
        model_available = {"fast_llm": fast_ok, "advanced_llm": adv_ok}
        if preferred_model and model_available[preferred_model] and not (high_complexity and preferred_model == "fast_llm"):
            primary_llm = preferred_model
            reasons.append(f"Routing policy selected {preferred_model}")
        elif high_complexity and adv_ok:
            primary_llm = "advanced_llm"
            reasons.append(
                f"Advanced LLM was chosen because estimated complexity ({classification.complexity_score:.2f}) indicates multi-step reasoning"
            )
        elif fast_ok:
            primary_llm = "fast_llm"
            reasons.append(
                f"Fast LLM was chosen for cost- and latency-efficient synthesis (complexity={classification.complexity_score:.2f})"
            )
        elif adv_ok:
            primary_llm = "advanced_llm"
            reasons.append("Advanced LLM was selected as fallback because Fast LLM is unavailable")
        else:
            primary_llm = ""
            if "calculator" in pipeline:
                reasons.append(
                    "LLM providers are currently unavailable; returning deterministic calculator output directly"
                )
            else:
                reasons.append(
                    "No LLM provider is currently available to generate a language response"
                )

        if primary_llm:
            pipeline.append(primary_llm)

        # 4. Verification step when required by task type or policy
        verification_required = bool(
            classification.requires_verification
            or policy_entry.get("verification_required", False)
            or classification.query_type in {"CALCULATION", "DOCUMENT_RETRIEVAL", "COMPLEX_REASONING", "VERIFICATION_REQUIRED"}
        )
        strategy = policy_entry.get("verification_strategy")
        use_llm_verifier = (strategy == "llm-assisted" if strategy and strategy != "none" else
                            classification.query_type in {"COMPLEX_REASONING", "VERIFICATION_REQUIRED"})

        if verification_required or (verifier_ok and primary_llm and strategy != "none"):
            pipeline.append("verifier")
            if verification_required:
                reasons.append("Verification was included to validate grounding, numeric accuracy, and completeness")

        # 5. Escalation and failure-fallback pathways
        fallback_pipeline: list[str] = []
        fast_comp = self.registry.get("fast_llm") if fast_ok else None
        adv_comp = self.registry.get("advanced_llm") if adv_ok else None
        distinct_models = distinct_model_components(fast_comp, adv_comp)

        if primary_llm == "fast_llm" and adv_ok:
            if distinct_models:
                escalation_pipeline = [
                    step if step != "fast_llm" else "advanced_llm"
                    for step in pipeline
                ]
                fallback_pipeline = list(escalation_pipeline)
        elif primary_llm == "advanced_llm" and adv_ok:
            escalation_pipeline = list(pipeline)
            if fast_ok and distinct_models:
                fallback_pipeline = [
                    step if step != "advanced_llm" else "fast_llm"
                    for step in pipeline
                ]

        def resolve_alternative(name: str, default: list[str]) -> list[str]:
            if name not in policy_entry:
                return default
            configured = policy_entry[name]
            target = next((step for step in configured if step in _MODELS), None)
            if not target or not model_available[target] or (target != primary_llm and not distinct_models):
                return []
            resolved = [step for step in pipeline if step in _TOOLS] + [target]
            if verification_required or (verifier_ok and "verifier" in configured and strategy != "none"):
                resolved.append("verifier")
            return resolved

        escalation_pipeline = resolve_alternative("escalation_pipeline", escalation_pipeline)
        fallback_pipeline = resolve_alternative("fallback_pipeline", fallback_pipeline)
        explanation = ". ".join(reasons) + "." if reasons else "Default adaptive pathway selected."
        return RoutingDecision(
            query_type=classification.query_type,
            pipeline=pipeline,
            escalation_pipeline=escalation_pipeline,
            fallback_pipeline=fallback_pipeline,
            max_escalations=max_escalations,
            verification_required=verification_required,
            use_llm_verifier=use_llm_verifier,
            explanation=explanation,
            unavailable_components=unavailable,
            requested_pipeline=requested_pipeline,
            max_corrective_attempts=policy_entry.get("max_corrective_attempts", 1),
        )
