"""Evaluate the adaptive NeuroRoute engine on the evaluation dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Config
from backend.core.execution_manager import ExecutionManager
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository
from backend.services.benchmark_service import evaluate_answer_correctness
from scripts.run_benchmark import offline_registry


def run_adaptive(limit: int = 20, dataset_path: Path | None = None) -> dict:
    cfg = Config(gemini_api_key="", database_url="sqlite:///:memory:")
    db = DatabaseManager(cfg.sqlite_path)
    repo = RequestRepository(db)
    registry = offline_registry(cfg)
    manager = ExecutionManager(config=cfg, registry=registry, repository=repo)

    ds_path = dataset_path or (ROOT / "datasets" / "sample_queries.json")
    with ds_path.open("r", encoding="utf-8") as fh:
        queries = json.load(fh)["queries"][:limit]

    rows = []
    for q in queries:
        res = manager.execute_query(
            query=q["query_text"],
            attachments=q.get("attachments") or [],
            force_baseline=False,
            persist=False,
        )
        score, method = evaluate_answer_correctness(
            query_item=q, actual_answer=res.get("answer", ""), status=res.get("status", "failed")
        )
        rows.append(
            {
                "query_id": q["query_id"],
                "category": q["expected_category"],
                "predicted_category": res["query_type"],
                "status": res["status"],
                "latency_ms": res["latency_ms"],
                "cost": res["estimated_cost"],
                "correctness": score,
                "evaluation_method": method,
                "escalation_count": res["escalation_count"],
                "verification": res["verification"],
                "route": res["route"],
            }
        )
    return {"system": "adaptive", "mode": "offline_mock", "count": len(rows), "results": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate adaptive NeuroRoute engine.")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args()
    out = run_adaptive(limit=args.limit, dataset_path=args.dataset)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
