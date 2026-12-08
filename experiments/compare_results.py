"""Compare stored Fixed Baseline vs Adaptive NeuroRoute benchmark metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Config
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare latest baseline vs adaptive benchmark results.")
    parser.add_argument("--benchmark-id", type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    db = DatabaseManager(cfg.sqlite_path)
    db.initialize()
    repo = RequestRepository(db)
    report = repo.get_benchmark_results(benchmark_id=args.benchmark_id)
    print(json.dumps({"benchmark_id": report["benchmark_id"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
