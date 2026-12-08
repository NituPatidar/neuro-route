"""Domain dataclasses mirroring NeuroRoute database entities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RequestRecord:
    id: str
    query: str
    created_at: str
    status: str
    query_type: str | None = None
    complexity_score: float | None = None
    routing_explanation: str | None = None
    attachments_json: str = "[]"
    error_message: str | None = None


@dataclass
class ExecutionRecord:
    id: str
    request_id: str
    component_name: str
    execution_order: int
    latency_ms: float
    status: str
    provider: str | None = None
    model_name: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost: float | None = None
    cost_status: str | None = None
    error_message: str | None = None
    metadata_json: str = "{}"


@dataclass
class ResponseRecord:
    id: str
    request_id: str
    final_answer: str | None
    confidence_score: float | None
    verification_status: str
    escalation_count: int = 0
    retry_count: int = 0
    total_latency_ms: float = 0.0
    total_cost: float | None = None
    confidence_method: str | None = None
    confidence_explanation: str | None = None
    route_json: str = "[]"
    details_json: str | None = None


@dataclass
class BenchmarkResultRecord:
    id: str
    benchmark_id: str
    system_type: str
    query_id: str
    expected_answer: str | None
    actual_answer: str | None
    correctness_result: float | None
    latency_ms: float
    cost: float | None
    execution_path: str
    created_at: str
    category: str | None = None
    query_text: str | None = None
    evaluation_method: str | None = None
    escalation_count: int = 0
    verification_status: str | None = None
    status: str = "completed"
    extra: dict[str, Any] = field(default_factory=dict)
