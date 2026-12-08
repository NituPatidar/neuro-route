"""Benchmark runner comparing fixed-pipeline baseline vs adaptive NeuroRoute."""

from __future__ import annotations

import json
import re
import random
from decimal import Decimal, InvalidOperation
from statistics import mean
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from sklearn.metrics import f1_score

from backend.config import BASE_DIR, Config
from backend.core.execution_manager import ExecutionManager
from backend.database.models import BenchmarkResultRecord
from backend.database.repositories import RequestRepository


_NUMBER_VALUE = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_FINANCIAL_CONCLUSION = re.compile(
    rf"\b(?:(?P<amount>(?:total|final)(?:\s+(?:amount|balance|value))?)"
    rf"|(?P<interest>interest(?:\s+(?:earned|accrued))?))\s*(?:is|=|:)\s*[$₹€£]?\s*(?P<value>{_NUMBER_VALUE})",
    re.I,
)


def _financial_conclusions(answer: str) -> dict[str, set[Decimal]]:
    result: dict[str, set[Decimal]] = {}
    for match in _FINANCIAL_CONCLUSION.finditer(answer.replace("−", "-")):
        role = "total_amount" if match["amount"] else "interest"
        result.setdefault(role, set()).add(Decimal(match["value"].replace(",", "")))
    return result


def evaluate_answer_correctness(
    *,
    query_item: dict[str, Any],
    actual_answer: str,
    status: str,
) -> tuple[float | None, str]:
    """Return a criterion score and its method. Missing criteria remain unscored."""
    if status != "completed" or not (actual_answer or "").strip():
        return 0.0, "execution_failed"

    expected = str(query_item.get("expected_answer") or "").strip()
    criteria = query_item.get("evaluation_criteria") or {}
    expected_numbers = criteria.get("expected_numbers") or []
    required_keywords = criteria.get("required_keywords") or []

    # 1. Objective numeric check (for calculation queries)
    if expected_numbers:
        financial_expected = _financial_conclusions(expected)
        if financial_expected:
            actual = _financial_conclusions(actual_answer)
            return float(all(actual.get(role) == values for role, values in financial_expected.items())), "financial_result_roles"
        matches = re.findall(r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?(?!\w)",
                             actual_answer.replace("−", "-"))
        try:
            values = {Decimal(value.replace(",", "")) for value in matches}
            expected_values = {Decimal(str(value)) for value in expected_numbers}
        except InvalidOperation:
            return 0.0, "invalid_numeric_criteria"
        return float(values == expected_values), "exact_numeric_set"

    # 2. Objective keyword/fact coverage check (for factual & RAG queries)
    if required_keywords:
        lower_ans = actual_answer.lower()
        hits = sum(1 for kw in required_keywords if str(kw).lower() in lower_ans)
        score = hits / len(required_keywords)
        return round(score, 3), "heuristic_keyword_coverage"

    # 3. Fallback reference token overlap (marked explicitly as lexical overlap heuristic)
    if expected:
        exp_tokens = {w for w in re.findall(r"[a-zA-Z0-9]+", expected.lower()) if len(w) > 3}
        ans_tokens = {w for w in re.findall(r"[a-zA-Z0-9]+", actual_answer.lower()) if len(w) > 3}
        if exp_tokens:
            overlap = len(exp_tokens & ans_tokens) / len(exp_tokens)
            return round(min(1.0, overlap * 1.4), 3), "heuristic_reference_overlap"

    return None, "unverified_criteria"


class BenchmarkService:
    """Runs identical query sets through Fixed Baseline and Adaptive NeuroRoute."""

    def __init__(
        self,
        *,
        config: Config,
        execution_manager: ExecutionManager,
        repository: RequestRepository,
    ) -> None:
        self.config = config
        self.execution_manager = execution_manager
        self.repository = repository

    def load_queries(self, dataset_path: Path | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        path = dataset_path or (BASE_DIR / "datasets" / "sample_queries.json")
        if not path.exists():
            raise FileNotFoundError(f"Benchmark dataset not found at {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        queries = data["queries"] if isinstance(data, dict) and "queries" in data else list(data)
        if limit is not None and limit > 0:
            queries = queries[:limit]
        return queries

    def run_offline_variants(
        self, *, queries: list[dict[str, Any]], hybrid_manager: ExecutionManager,
        repeats: int = 1, seed: int = 42,
    ) -> dict[str, Any]:
        """Run interleaved mock comparisons without persisting prompts or answers."""
        managers = {
            "advanced_only": (self.execution_manager, True, False),
            "rules": (self.execution_manager, False, False),
            "hybrid": (hybrid_manager, False, False),
            "full": (hybrid_manager, False, True),
        }
        if not queries or repeats < 1:
            raise ValueError("Provide queries and at least one repeat.")
        for manager in (self.execution_manager, hybrid_manager):
            for tier in ("advanced_llm", "fast_llm", "verifier"):
                component = manager.registry.get(tier)
                if component is None or component.provider.provider_name != "offline_mock":
                    raise ValueError("Offline benchmarking requires an offline mock provider.")
        rng = random.Random(seed)
        rows = []
        for repeat in range(repeats):
            for item in queries:
                order = list(managers)
                rng.shuffle(order)
                for variant in order:
                    manager, baseline, adaptation = managers[variant]
                    result = manager.execute_query(
                        query=item["query_text"], attachments=item.get("attachments") or [],
                        force_baseline=baseline, allow_adaptation=adaptation, persist=False,
                    )
                    route = result["route"]
                    error = result.get("final_error") or {}
                    rows.append({
                        "variant": variant, "query_id": item["query_id"], "repeat": repeat,
                        "status": result["status"], "error_code": error.get("code"),
                        "category": result["query_type"], "expected_category": item["expected_category"],
                        "route": route, "attempts": len(result.get("attempt_trace", [])),
                        "planned_route": result.get("planned_route", []),
                        "terminal_reason": result["terminal_decision"]["reason_code"],
                        "selected_tier": result.get("candidate_selection", {}).get("selected_model_tier"),
                        "selected_candidate_id": result.get("selected_candidate_id"),
                        "transition_reasons": [event["decision_reason_code"] for event in result.get("escalation_history", [])],
                        "known_cost_missing_calls": result.get("unknown_cost_calls"),
                        "verification_completeness": (result.get("assessment") or {}).get("verification_completeness"),
                        "verification": result["verification"], "escalations": result["escalation_count"],
                        "recovered": result["status"] == "completed" and any(
                            warning["component"] in {"fast_llm", "advanced_llm"}
                            for warning in result.get("execution_warnings", [])
                        ),
                        "requires_retrieval": bool(item.get("expected_constraints", {}).get("requires_retrieval")),
                        "requires_calculation": bool(item.get("expected_constraints", {}).get("requires_calculation")),
                        "latency_ms": result["latency_ms"], "cost": result["estimated_cost"],
                        "cost_complete": result.get("cost_complete", False),
                        "input_tokens": result.get("total_input_tokens"), "output_tokens": result.get("total_output_tokens"),
                        "quality": "unreviewed_mock",
                    })
        summary = {}
        for variant in managers:
            sample = [row for row in rows if row["variant"] == variant]
            times = sorted(row["latency_ms"] for row in sample)
            known_costs = [row["cost"] for row in sample if row["cost"] is not None]
            completed = sum(row["status"] == "completed" for row in sample)
            tool_cases = [(row, tool) for row in sample for condition, tool in (
                ("requires_calculation", "calculator"), ("requires_retrieval", "rag_pipeline")
            ) if row[condition]]
            summary[variant] = {
                "n": len(sample), "completed": completed, "completion_rate": completed / len(sample),
                "recovered": sum(row["recovered"] for row in sample),
                "escalated": sum(row["escalations"] > 0 for row in sample),
                "mean_latency_ms": mean(times), "p50_latency_ms": times[(len(times) - 1) // 2],
                "p95_latency_ms": times[(95 * len(times) - 1) // 100],
                "known_cost_subtotal": sum(known_costs) if known_costs else None,
                "unknown_cost_count": sum(not row["cost_complete"] for row in sample),
                "routing_macro_f1": f1_score([row["expected_category"] for row in sample],
                                             [row["category"] for row in sample], average="macro", zero_division=0),
                "mandatory_tool_recall": (
                    sum(tool in row["route"] for row, tool in tool_cases) / len(tool_cases) if tool_cases else None
                ),
                "quality_reviewed": 0,
            }
        eligible = {(row["query_id"], row["repeat"]) for row in rows
                    if row["variant"] == "advanced_only" and row["status"] == "completed"}
        paired = {}
        for variant in ("rules", "hybrid", "full"):
            count = sum(row["variant"] == variant and row["status"] == "completed"
                        and (row["query_id"], row["repeat"]) in eligible for row in rows)
            paired[variant] = {"common_completed": count, "missing_pairs": len(queries) * repeats - count}
        return {
            "manifest": {"mode": "offline_mock", "seed": seed, "repeats": repeats, "query_count": len(queries),
                         "warmup": "none; component instances reused", "provider_calls_are_live": False},
            "summary": summary, "paired": paired, "rows": rows,
        }

    def run_benchmark(
        self,
        *,
        queries: list[dict[str, Any]] | None = None,
        dataset_path: Path | None = None,
        limit: int = 15,
        persist_traces: bool = False,
    ) -> dict[str, Any]:
        selected = queries if queries is not None else self.load_queries(dataset_path=dataset_path, limit=limit)
        if not selected:
            raise ValueError("Benchmark dataset contains no queries to evaluate.")

        benchmark_id = f"bench-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        created_at = datetime.now(timezone.utc).isoformat()
        records: list[BenchmarkResultRecord] = []

        for item in selected:
            query_id = str(item.get("query_id") or uuid.uuid4())
            query_text = str(item.get("query_text") or "")
            category = str(item.get("expected_category") or "UNKNOWN")
            expected_answer = str(item.get("expected_answer") or "")
            attachments = item.get("attachments") or []

            for sys_type, force_baseline in (("baseline", True), ("adaptive", False)):
                res = self.execution_manager.execute_query(
                    query=query_text,
                    attachments=attachments,
                    force_baseline=force_baseline,
                    persist=persist_traces,
                )
                correctness, eval_method = evaluate_answer_correctness(
                    query_item=item,
                    actual_answer=res.get("answer", ""),
                    status=res.get("status", "failed"),
                )
                records.append(
                    BenchmarkResultRecord(
                        id=str(uuid.uuid4()),
                        benchmark_id=benchmark_id,
                        system_type=sys_type,
                        query_id=query_id,
                        category=category,
                        query_text=query_text,
                        expected_answer=expected_answer,
                        actual_answer=res.get("answer", ""),
                        correctness_result=correctness,
                        evaluation_method=eval_method,
                        latency_ms=float(res.get("latency_ms") or 0.0),
                        cost=res.get("estimated_cost") if res.get("cost_complete") else None,
                        execution_path=json.dumps(res.get("route") or []),
                        escalation_count=int(res.get("escalation_count") or 0),
                        verification_status=str(res.get("verification") or "unverified"),
                        status=str(res.get("status") or "failed"),
                        created_at=created_at,
                    )
                )

        self.repository.save_benchmark_results(records)
        return self.repository.get_benchmark_results(benchmark_id)
