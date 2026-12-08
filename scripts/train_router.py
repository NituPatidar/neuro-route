"""Train a local text classifier while keeping the benchmark frozen."""

import hashlib
import json
from pathlib import Path
import random
import re
import sys

import sklearn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import ParameterGrid

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.core.classifier import QUERY_CATEGORIES, ComplexityEstimator

SEED = 42
FAMILIES = ROOT / "datasets" / "routing_families.json"
BENCHMARK = ROOT / "datasets" / "sample_queries.json"


def normalized(query):
    return " ".join(re.findall(r"\w+", query.casefold()))


def prepare_splits():
    families = json.loads(FAMILIES.read_text(encoding="utf-8"))
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    frozen = benchmark["queries"] if isinstance(benchmark, dict) else benchmark
    seen = {normalized(row["query_text"]) for row in frozen}
    rng = random.Random(SEED)
    splits = {name: [] for name in ("train", "validation", "test")}
    for label in QUERY_CATEGORIES:
        groups = list(enumerate(families[label]))
        rng.shuffle(groups)
        for position, (index, stem) in enumerate(groups):
            split = "train" if position < 7 else "validation" if position < 8 else "test"
            has_attachment = label == "DOCUMENT_RETRIEVAL" and index % 2 == 0
            for query in (f"{stem}?", f"Please {stem[0].lower()}{stem[1:]}."):
                key = normalized(query)
                if key in seen:
                    raise ValueError("Duplicate normalized query in corpus or frozen benchmark.")
                seen.add(key)
                splits[split].append({
                    "family": f"{label}:{index}", "query": query, "label": label,
                    "attachments": ["synthetic attachment"] if has_attachment else [],
                    "required_tools": {
                        "calculator": label == "CALCULATION",
                        "retrieval": label == "DOCUMENT_RETRIEVAL",
                        "verification": label != "SIMPLE",
                    },
                })
    return splits


def evaluate(estimator, rows):
    actual = [row["label"] for row in rows]
    results = [estimator.estimate(row["query"], row["attachments"]) for row in rows]
    inferred = [result.query_type for result in results]
    report = classification_report(actual, inferred, labels=QUERY_CATEGORIES, output_dict=True, zero_division=0)
    report["confusion_matrix"] = confusion_matrix(actual, inferred, labels=QUERY_CATEGORIES).tolist()
    report["mandatory_tool_recall"] = {}
    for tool, field in (("calculator", "requires_calculation"), ("retrieval", "requires_retrieval"),
                        ("verification", "requires_verification")):
        expected = [result for row, result in zip(rows, results) if row["required_tools"][tool]]
        report["mandatory_tool_recall"][tool] = sum(getattr(result, field) for result in expected) / len(expected)
    return report


def main():
    splits = prepare_splits()
    train = splits["train"]
    model = ComplexityEstimator.train_classifier([row["query"] for row in train], [row["label"] for row in train])
    pipeline = model._sklearn_pipeline
    settings = list(ParameterGrid({"threshold": [0.35, 0.55, 0.70], "margin": [0.10, 0.15]}))
    best_score = -1.0
    best_setting = None
    for setting in reversed(settings):
        model.threshold = setting["threshold"]
        model.margin = setting["margin"]
        score = evaluate(model, splits["validation"])["macro avg"]["f1-score"]
        if score > best_score:
            best_score, best_setting = score, setting
    model.threshold, model.margin = best_setting["threshold"], best_setting["margin"]
    models = {
        "rules": ComplexityEstimator(),
        "ml_with_safety_rules": ComplexityEstimator(pipeline, mode="ml"),
        "hybrid": model,
    }
    vectorizer, classifier = pipeline["tfidf"], pipeline["clf"]
    manifest = {
        "schema": 1, "sklearn": sklearn.__version__, "seed": SEED,
        "labels": classifier.classes_.tolist(), "metric_label_order": list(QUERY_CATEGORIES),
        **best_setting, "validation_macro_f1": best_score,
        "source": "Locally authored synthetic query families, no human validation",
        "families_sha256": hashlib.sha256(FAMILIES.read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(BENCHMARK.read_bytes()).hexdigest(),
        "split_counts": {name: len(rows) for name, rows in splits.items()},
        "metrics": {name: evaluate(estimator, splits["test"]) for name, estimator in models.items()},
    }
    artifact = {
        "manifest": manifest, "vocabulary": {term: int(index) for term, index in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.tolist(), "coefficients": classifier.coef_.tolist(),
        "intercepts": classifier.intercept_.tolist(),
    }
    target = ROOT / "models" / "routing_model.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"artifact": str(target), "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
