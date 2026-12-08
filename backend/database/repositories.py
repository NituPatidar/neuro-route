"""Repository layer for persisting and querying NeuroRoute records."""

from __future__ import annotations

import json
from typing import Any

from backend.database.db import DatabaseManager
from backend.database.models import (
    BenchmarkResultRecord,
    ExecutionRecord,
    RequestRecord,
    ResponseRecord,
)


class RequestRepository:
    """Handles persistence for requests, executions, responses, and benchmarks."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def save_request_trace(
        self,
        request_rec: RequestRecord,
        executions: list[ExecutionRecord],
        response_rec: ResponseRecord | None,
    ) -> None:
        """Persist a request, all its component executions, and its final response atomically."""
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO requests (
                    id, query, query_type, complexity_score, routing_explanation,
                    attachments_json, created_at, status, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_rec.id,
                    request_rec.query,
                    request_rec.query_type,
                    request_rec.complexity_score,
                    request_rec.routing_explanation,
                    request_rec.attachments_json,
                    request_rec.created_at,
                    request_rec.status,
                    request_rec.error_message,
                ),
            )
            for ex in executions:
                conn.execute(
                    """
                    INSERT INTO executions (
                        id, request_id, component_name, execution_order, provider,
                        model_name, latency_ms, input_tokens, output_tokens,
                        estimated_cost, cost_status, status, error_message, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ex.id,
                        ex.request_id,
                        ex.component_name,
                        ex.execution_order,
                        ex.provider,
                        ex.model_name,
                        ex.latency_ms,
                        ex.input_tokens,
                        ex.output_tokens,
                        ex.estimated_cost,
                        ex.cost_status,
                        ex.status,
                        ex.error_message,
                        ex.metadata_json,
                    ),
                )
            if response_rec is not None:
                conn.execute(
                    """
                    INSERT INTO responses (
                        id, request_id, final_answer, confidence_score,
                        confidence_method, confidence_explanation, verification_status,
                        escalation_count, retry_count, total_latency_ms, total_cost, route_json, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        response_rec.id,
                        response_rec.request_id,
                        response_rec.final_answer,
                        response_rec.confidence_score,
                        response_rec.confidence_method,
                        response_rec.confidence_explanation,
                        response_rec.verification_status,
                        response_rec.escalation_count,
                        response_rec.retry_count,
                        response_rec.total_latency_ms,
                        response_rec.total_cost,
                        response_rec.route_json,
                        response_rec.details_json,
                    ),
                )

    def list_requests(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """Return recent requests joined with their summary response fields."""
        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    r.id, r.query, r.query_type, r.complexity_score,
                    r.routing_explanation, r.created_at, r.status, r.error_message,
                    resp.final_answer, resp.confidence_score, resp.verification_status,
                    resp.escalation_count, resp.retry_count, resp.total_latency_ms,
                    resp.total_cost, resp.route_json
                FROM requests r
                LEFT JOIN responses resp ON resp.request_id = r.id
                ORDER BY r.created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["route"] = json.loads(item.pop("route_json") or "[]")
            results.append(item)
        return results

    def delete_request(self, request_id: str) -> None:
        """Delete the saved request and its cascading execution and response records."""
        with self.db.connection() as conn:
            conn.execute("DELETE FROM requests WHERE id = ?", (request_id,))

    def remove_request_attachment(
        self, request_id: str, index: int, expected: list[str]
    ) -> tuple[str, list[str]]:
        """Remove one saved filename if the caller's attachment list is current."""
        with self.db.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT attachments_json FROM requests WHERE id = ?", (request_id,)).fetchone()
            if row is None:
                return "missing", []
            attachments = json.loads(row["attachments_json"] or "[]")
            if attachments != expected:
                return "conflict", attachments
            attachments.pop(index)
            conn.execute(
                "UPDATE requests SET attachments_json = ? WHERE id = ?",
                (json.dumps(attachments), request_id),
            )
            return "removed", attachments

    def get_request_trace(self, request_id: str) -> dict[str, Any] | None:
        """Return complete request, execution steps, and response for a request ID."""
        with self.db.connection() as conn:
            req_row = conn.execute(
                "SELECT * FROM requests WHERE id = ?", (request_id,)
            ).fetchone()
            if req_row is None:
                return None

            exec_rows = conn.execute(
                """
                SELECT * FROM executions
                WHERE request_id = ?
                ORDER BY execution_order ASC
                """,
                (request_id,),
            ).fetchall()

            resp_row = conn.execute(
                "SELECT * FROM responses WHERE request_id = ?", (request_id,)
            ).fetchone()

        req_dict = dict(req_row)
        req_dict["attachments"] = json.loads(req_dict.pop("attachments_json") or "[]")

        executions: list[dict[str, Any]] = []
        for row in exec_rows:
            ex = dict(row)
            meta = json.loads(ex.pop("metadata_json") or "{}")
            ex["metadata"] = meta
            ex["error_code"] = meta.get("error_code")
            executions.append(ex)

        response = dict(resp_row) if resp_row else None
        if response is not None:
            response["route"] = json.loads(response.pop("route_json") or "[]")
            details_json = response.pop("details_json", None)
            if details_json:
                details = json.loads(details_json)
                if isinstance(details, dict):
                    response.update(details)
            elif executions:
                details = executions[-1]["metadata"].get("result_details")
                if isinstance(details, dict):
                    response.update(details)

        return {
            "request": req_dict,
            "executions": executions,
            "response": response,
        }

    def get_analytics_summary(self) -> dict[str, Any]:
        """Compute aggregate request, latency, cost, model usage, and escalation metrics."""
        with self.db.connection() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS request_count,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_count,
                    SUM(CASE WHEN status != 'completed' THEN 1 ELSE 0 END) AS failed_count
                FROM requests
                """
            ).fetchone()

            resp_stats = conn.execute(
                """
                SELECT
                    AVG(total_latency_ms) AS avg_latency_ms,
                    AVG(total_cost) AS avg_cost,
                    SUM(total_cost) AS total_cost,
                    SUM(CASE WHEN total_cost IS NULL THEN 1
                        WHEN json_valid(details_json) THEN
                            CASE WHEN json_extract(details_json, '$.cost_complete') = 0 THEN 1 ELSE 0 END
                        ELSE 0 END) AS incomplete_cost_requests,
                    AVG(confidence_score) AS avg_confidence,
                    SUM(CASE WHEN escalation_count > 0 THEN 1 ELSE 0 END) AS escalated_requests,
                    SUM(CASE WHEN verification_status = 'failed' THEN 1 ELSE 0 END) AS verification_failures
                FROM responses
                """
            ).fetchone()

            latencies = [
                row["total_latency_ms"]
                for row in conn.execute(
                    "SELECT total_latency_ms FROM responses WHERE total_latency_ms IS NOT NULL ORDER BY total_latency_ms ASC"
                ).fetchall()
            ]

            component_rows = conn.execute(
                """
                SELECT
                    component_name,
                    COALESCE(model_name, component_name) AS model_label,
                    COUNT(*) AS call_count,
                    AVG(latency_ms) AS avg_latency_ms,
                    SUM(COALESCE(input_tokens, 0)) AS total_input_tokens,
                    SUM(COALESCE(output_tokens, 0)) AS total_output_tokens,
                    SUM(estimated_cost) AS total_cost,
                    SUM(CASE WHEN estimated_cost IS NULL AND cost_status != 'not_applicable'
                             THEN 1 ELSE 0 END) AS unknown_cost_count
                FROM executions
                GROUP BY component_name, COALESCE(model_name, component_name)
                ORDER BY call_count DESC
                """
            ).fetchall()

            query_type_rows = conn.execute(
                """
                SELECT query_type, COUNT(*) AS count
                FROM requests
                GROUP BY query_type
                ORDER BY count DESC
                """
            ).fetchall()

        request_count = int(totals["request_count"] or 0)
        completed_count = int(totals["completed_count"] or 0)
        escalated_requests = int(resp_stats["escalated_requests"] or 0)
        verification_failures = int(resp_stats["verification_failures"] or 0)

        median_latency = 0.0
        p95_latency = 0.0
        if latencies:
            mid = len(latencies) // 2
            median_latency = (
                latencies[mid]
                if len(latencies) % 2 == 1
                else (latencies[mid - 1] + latencies[mid]) / 2.0
            )
            p95_idx = min(len(latencies) - 1, max(0, int(0.95 * (len(latencies) - 1))))
            p95_latency = latencies[p95_idx]

        return {
            "request_count": request_count,
            "completed_count": completed_count,
            "failed_count": int(totals["failed_count"] or 0),
            "success_rate": (completed_count / request_count) if request_count else 0.0,
            "average_latency_ms": float(resp_stats["avg_latency_ms"] or 0.0),
            "median_latency_ms": float(median_latency),
            "p95_latency_ms": float(p95_latency),
            "average_cost": float(resp_stats["avg_cost"]) if resp_stats["avg_cost"] is not None else 0.0,
            "total_cost": float(resp_stats["total_cost"] or 0.0),
            "known_cost_subtotal": resp_stats["total_cost"],
            "known_average_cost": resp_stats["avg_cost"],
            "incomplete_cost_requests": int(resp_stats["incomplete_cost_requests"] or 0),
            "average_confidence": float(resp_stats["avg_confidence"] or 0.0),
            "escalation_frequency": (escalated_requests / request_count) if request_count else 0.0,
            "verification_failure_rate": (verification_failures / request_count) if request_count else 0.0,
            "model_usage": [dict(r) for r in component_rows],
            "query_type_distribution": [dict(r) for r in query_type_rows],
        }

    def save_benchmark_results(self, records: list[BenchmarkResultRecord]) -> None:
        """Persist benchmark evaluation rows."""
        with self.db.connection() as conn:
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO benchmark_results (
                        id, benchmark_id, system_type, query_id, category, query_text,
                        expected_answer, actual_answer, correctness_result, evaluation_method,
                        latency_ms, cost, execution_path, escalation_count,
                        verification_status, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.id,
                        rec.benchmark_id,
                        rec.system_type,
                        rec.query_id,
                        rec.category,
                        rec.query_text,
                        rec.expected_answer,
                        rec.actual_answer,
                        rec.correctness_result,
                        rec.evaluation_method,
                        rec.latency_ms,
                        rec.cost,
                        rec.execution_path,
                        rec.escalation_count,
                        rec.verification_status,
                        rec.status,
                        rec.created_at,
                    ),
                )

    def get_latest_benchmark_id(self) -> str | None:
        """Return the most recent benchmark_id if any exist."""
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT benchmark_id FROM benchmark_results
                ORDER BY created_at DESC LIMIT 1
                """
            ).fetchone()
        return row["benchmark_id"] if row else None

    def get_benchmark_results(self, benchmark_id: str | None = None) -> dict[str, Any]:
        """Return detailed rows and baseline-vs-adaptive summary for a benchmark run."""
        target_id = benchmark_id or self.get_latest_benchmark_id()
        if not target_id:
            return {"benchmark_id": None, "summary": {}, "results": []}

        with self.db.connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM benchmark_results
                WHERE benchmark_id = ?
                ORDER BY system_type ASC, query_id ASC
                """,
                (target_id,),
            ).fetchall()

        items: list[dict[str, Any]] = []
        grouped: dict[str, list[dict[str, Any]]] = {"baseline": [], "adaptive": []}
        for r in rows:
            d = dict(r)
            d["execution_path"] = json.loads(d["execution_path"] or "[]")
            items.append(d)
            grouped.setdefault(d["system_type"], []).append(d)

        summary: dict[str, Any] = {}
        for sys_type, sys_rows in grouped.items():
            if not sys_rows:
                continue
            latencies = sorted(float(x["latency_ms"] or 0.0) for x in sys_rows)
            costs = [float(x["cost"]) for x in sys_rows if x["cost"] is not None]
            correct_vals = [float(x["correctness_result"]) for x in sys_rows if x["correctness_result"] is not None]
            escalations = sum(1 for x in sys_rows if (x["escalation_count"] or 0) > 0)
            ver_failures = sum(1 for x in sys_rows if x["verification_status"] == "failed")
            completed = sum(1 for x in sys_rows if x["status"] == "completed")
            mid = len(latencies) // 2
            median_lat = (
                latencies[mid]
                if len(latencies) % 2 == 1
                else (latencies[mid - 1] + latencies[mid]) / 2.0
            )
            p95_idx = min(len(latencies) - 1, max(0, int(0.95 * (len(latencies) - 1))))
            summary[sys_type] = {
                "total_queries": len(sys_rows),
                "completed_count": completed,
                "completion_rate": completed / len(sys_rows),
                "accuracy": (sum(correct_vals) / len(correct_vals)) if correct_vals else None,
                "avg_latency_ms": sum(latencies) / len(latencies),
                "median_latency_ms": median_lat,
                "p95_latency_ms": latencies[p95_idx],
                "avg_cost": (sum(costs) / len(costs)) if costs else None,
                "total_cost": sum(costs) if costs else None,
                "escalation_rate": escalations / len(sys_rows),
                "verification_failure_rate": ver_failures / len(sys_rows),
            }

        return {
            "benchmark_id": target_id,
            "summary": summary,
            "results": items,
        }
