"""Run four offline NeuroRoute benchmark variants and write local artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.components.registry import ComponentRegistry
from backend.config import Config
from backend.core.execution_manager import ExecutionManager
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository
from backend.providers.base import ModelProvider, ProviderResponse
from backend.services.benchmark_service import BenchmarkService


class OfflineProvider(ModelProvider):
    provider_name = "offline_mock"

    def is_configured(self):
        return True

    def estimate_cost(self, model_name, input_tokens, output_tokens):
        return None, "unavailable"

    def generate(self, prompt, *, model_name, system_instruction=None, **kwargs):
        if system_instruction == "You are a strict factual and completeness verifier.":
            answer = "UNCERTAIN\nOffline fixture has no independent verifier verdict."
        else:
            answer = "Offline fixture response. This deterministic placeholder exercises the selected execution route."
        return ProviderResponse(answer, self.provider_name, model_name, 0.0)


def offline_registry(config):
    registry = ComponentRegistry.from_config(config, OfflineProvider())
    registry.get("rag_pipeline").prefer_sentence_transformers = False
    return registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=25, help="Use 0 for the full dataset.")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "offline_benchmark")
    args = parser.parse_args()
    if args.limit < 0 or args.repeats < 1:
        parser.error("limit must be nonnegative and repeats must be positive")
    cfg = Config(gemini_api_key="", database_url="sqlite:///:memory:", routing_classifier_mode="rules")
    hybrid_cfg = Config(gemini_api_key="", database_url="sqlite:///:memory:", routing_classifier_mode="hybrid")
    db = DatabaseManager(cfg.sqlite_path)
    repo = RequestRepository(db)
    rules = ExecutionManager(config=cfg, registry=offline_registry(cfg), repository=repo)
    hybrid = ExecutionManager(config=hybrid_cfg, registry=offline_registry(hybrid_cfg), repository=repo)
    service = BenchmarkService(config=cfg, execution_manager=rules, repository=repo)
    queries = service.load_queries(args.dataset, args.limit)
    results = service.run_offline_variants(queries=queries, hybrid_manager=hybrid, repeats=args.repeats, seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = results["rows"]
    with (args.output / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({
            key: json.dumps(value) if isinstance(value, (dict, list)) else value
            for key, value in row.items()
        } for row in rows)
    report = [
        "# Offline benchmark", "",
        "Provider responses were scripted. Latencies measure local execution and model cost is unavailable.", "",
        "| Variant | Runs | Completed | Routing macro F1 | Mean ms | P95 ms | Unknown cost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in results["summary"].items():
        report.append(
            f"| {name} | {metrics['n']} | {metrics['completed']} | {metrics['routing_macro_f1']:.3f} | "
            f"{metrics['mean_latency_ms']:.2f} | {metrics['p95_latency_ms']:.2f} | {metrics['unknown_cost_count']} |"
        )
    report.extend(("", "Answer quality was unreviewed. No provider savings can be inferred from this run."))
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": results["summary"], "paired": results["paired"]}, indent=2))


if __name__ == "__main__":
    main()
