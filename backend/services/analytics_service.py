"""Analytics aggregation service combining request history and pricing metadata."""

from __future__ import annotations

from typing import Any

from backend.database.repositories import RequestRepository
from backend.services.cost_tracker import CostTracker


class AnalyticsService:
    """Provides aggregate runtime metrics and benchmark summaries."""

    def __init__(self, repository: RequestRepository, cost_tracker: CostTracker) -> None:
        self.repository = repository
        self.cost_tracker = cost_tracker

    def get_analytics(self) -> dict[str, Any]:
        summary = self.repository.get_analytics_summary()
        latest_bench = self.repository.get_benchmark_results()
        summary["pricing"] = self.cost_tracker.get_pricing_summary()
        summary["latest_benchmark"] = {
            "benchmark_id": latest_bench.get("benchmark_id"),
            "summary": latest_bench.get("summary", {}),
        }
        return summary
