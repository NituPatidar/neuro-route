"""Pricing configuration loader and cost estimation service."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


class CostTracker:
    """Loads model pricing tables and calculates request/component costs."""

    def __init__(self, pricing_path: Path) -> None:
        self.pricing_path = pricing_path
        self.last_updated: str = "unknown"
        self.currency: str = "USD"
        self.models: dict[str, dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        """Load pricing configuration from YAML."""
        if not self.pricing_path.exists():
            self.models = {}
            return
        with self.pricing_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        self.last_updated = str(data.get("last_updated", "unknown"))
        self.currency = str(data.get("currency", "USD"))
        self.models = dict(data.get("models") or {})

    def calculate_cost(
        self,
        model_name: str | None,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> tuple[float | None, str]:
        """Return (estimated_usd_cost, status) using actual token counts and pricing table."""
        if not model_name or input_tokens is None or output_tokens is None:
            return None, "unavailable"
        pricing = self.models.get(model_name)
        if not pricing:
            return None, "unavailable"
        input_rate = float(pricing.get("input_per_1m", 0.0))
        output_rate = float(pricing.get("output_per_1m", 0.0))
        cost = (input_tokens / 1_000_000.0) * input_rate + (
            output_tokens / 1_000_000.0
        ) * output_rate
        return round(cost, 8), "estimated"

    def get_pricing_summary(self) -> dict[str, Any]:
        """Return pricing metadata for inspection."""
        return {
            "last_updated": self.last_updated,
            "currency": self.currency,
            "models": self.models,
        }
