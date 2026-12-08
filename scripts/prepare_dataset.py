"""Prepare the 180-query NeuroRoute application evaluation dataset and optional LLMRouterBench subset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT = BASE_DIR / "datasets" / "sample_queries.json"


def _build_simple_queries() -> list[dict[str, Any]]:
    topics = [
        ("What is supervised learning?", ["labeled", "training"], "Machine learning on labeled input-output pairs."),
        ("What is unsupervised learning?", ["unlabeled", "patterns"], "Machine learning that finds patterns in unlabeled data."),
        ("Define overfitting in machine learning.", ["training", "generalize"], "When a model memorizes training data and generalizes poorly."),
        ("What does HTTP stand for?", ["Hypertext", "Transfer", "Protocol"], "Hypertext Transfer Protocol."),
        ("What is the capital of Japan?", ["Tokyo"], "Tokyo is the capital of Japan."),
        ("What is photosynthesis?", ["light", "plants"], "Process by which plants convert light energy into chemical energy."),
        ("Explain what an API is in one paragraph.", ["interface", "software"], "An Application Programming Interface allowing software components to communicate."),
        ("What is SQL used for?", ["database", "query"], "Structured Query Language for managing and querying relational databases."),
        ("What is a primary key in a relational database?", ["unique", "row"], "A column or set of columns that uniquely identifies each row in a table."),
        ("What does DNS stand for?", ["Domain", "Name", "System"], "Domain Name System."),
        ("What is RAM in a computer?", ["memory", "volatile"], "Random Access Memory, volatile working memory for active programs."),
        ("Explain what Docker containers are.", ["isolated", "application"], "Lightweight isolated environments packaging an application and its dependencies."),
        ("What is the boiling point of water at sea level in Celsius?", ["100"], "100 degrees Celsius."),
        ("Who wrote the novel 1984?", ["George Orwell"], "George Orwell."),
        ("What is JSON?", ["JavaScript", "Object", "Notation"], "JavaScript Object Notation, a lightweight text data-interchange format."),
        ("What is Git used for?", ["version", "control"], "Distributed version control system for tracking source code changes."),
        ("Define latency in software systems.", ["time", "delay"], "The time delay between a request being sent and a response starting."),
        ("What is caching?", ["store", "faster"], "Storing frequently accessed data in fast storage for quicker retrieval."),
        ("What does CPU stand for?", ["Central", "Processing", "Unit"], "Central Processing Unit."),
        ("What is a hash table?", ["key", "value"], "A data structure mapping keys to values using a hash function."),
        ("What is encryption?", ["cipher", "plaintext"], "Converting readable plaintext into encoded ciphertext to protect confidentiality."),
        ("What is TCP?", ["Transmission", "Control", "Protocol"], "Transmission Control Protocol, a reliable connection-oriented transport protocol."),
        ("What is a neural network activation function?", ["non-linear", "output"], "A mathematical function introducing non-linearity into a neuron's output."),
        ("What is tokenization in NLP?", ["text", "tokens"], "Splitting raw text into smaller units called tokens."),
        ("What is a vector embedding?", ["numerical", "vector"], "A dense numerical vector representation capturing semantic meaning."),
        ("What is REST in web development?", ["Representational", "State", "Transfer"], "Representational State Transfer architectural style for web APIs."),
        ("What is an index in a database?", ["lookup", "faster"], "A data structure that speeds up data retrieval operations on a table."),
        ("What is gradient descent?", ["loss", "optimize"], "An optimization algorithm that iteratively adjusts parameters to minimize a loss function."),
        ("What is a unit test?", ["function", "isolated"], "An automated test verifying the behavior of an isolated unit of code."),
        ("What is CI/CD?", ["integration", "deployment"], "Continuous Integration and Continuous Deployment/Delivery."),
        ("What does HTTPS add over HTTP?", ["TLS", "encryption"], "Transport Layer Security (TLS/SSL) encryption and server authentication."),
        ("What is a relational join?", ["tables", "combine"], "Combining rows from two or more tables based on a related column."),
        ("What is precision in classification metrics?", ["positive", "predictions"], "Proportion of positive predictions that are actually correct."),
        ("What is recall in classification metrics?", ["actual", "positives"], "Proportion of actual positives correctly identified by a model."),
        ("What is Markdown?", ["markup", "formatting"], "A lightweight plain-text markup language for formatting documents."),
        ("What is Python's pip?", ["package", "installer"], "The standard package installer for Python."),
        ("What is a virtual environment in Python?", ["isolated", "dependencies"], "An isolated Python workspace with its own installed packages."),
        ("What is SQLite?", ["embedded", "database"], "A lightweight serverless embedded SQL database engine."),
        ("What is CORS?", ["Cross-Origin", "Resource", "Sharing"], "Cross-Origin Resource Sharing HTTP header mechanism."),
        ("What is semantic versioning?", ["major", "minor", "patch"], "A versioning scheme using MAJOR.MINOR.PATCH numbers."),
    ]
    queries = []
    for idx, (text, kws, exp) in enumerate(topics, start=1):
        queries.append(
            {
                "query_id": f"SIMPLE-{idx:03d}",
                "query_text": text,
                "expected_category": "SIMPLE",
                "expected_capability": "fast_llm",
                "expected_answer": exp,
                "evaluation_criteria": {"required_keywords": kws},
                "expected_constraints": {"max_escalations": 1, "requires_retrieval": False, "requires_calculation": False},
                "evaluation_notes": "Single-turn factual question suitable for lightweight fast LLM.",
            }
        )
    return queries


def _build_calculation_queries() -> list[dict[str, Any]]:
    queries = []
    # 15 arithmetic expressions
    arithmetic_cases = [
        ("What is 245 + 378?", 623),
        ("Calculate 1450 - 689.", 761),
        ("Compute 36 * 24.", 864),
        ("Evaluate 1440 / 12.", 120),
        ("What is (18 + 22) * 5?", 200),
        ("Calculate 2^10.", 1024),
        ("Compute sqrt(225) + 15.", 30),
        ("Evaluate (100 - 28) / 9.", 8),
        ("What is 17 * 19 + 7?", 330),
        ("Calculate 5000 / 25 * 3.", 600),
        ("What is sqrt(625)?", 25),
        ("Compute (12 * 12) - (5 * 8).", 104),
        ("Evaluate 750 + 250 - 125.", 875),
        ("What is 3^4 + 19?", 100),
        ("Calculate (90 + 30) / 4.", 30),
    ]
    for i, (text, ans) in enumerate(arithmetic_cases, start=1):
        queries.append(
            {
                "query_id": f"CALC-{i:03d}",
                "query_text": text,
                "expected_category": "CALCULATION",
                "expected_capability": "calculator",
                "expected_answer": str(ans),
                "evaluation_criteria": {"expected_numbers": [ans]},
                "expected_constraints": {"requires_calculation": True},
                "evaluation_notes": "Exact deterministic arithmetic computation.",
            }
        )

    # 10 percentage calculations
    pct_cases = [
        (10, 500), (15, 2400), (20, 850), (25, 1600), (12, 3000),
        (5, 12000), (18, 4000), (30, 900), (8, 2500), (45, 200),
    ]
    for j, (pct, base) in enumerate(pct_cases, start=16):
        val = round((pct / 100.0) * base, 2)
        queries.append(
            {
                "query_id": f"CALC-{j:03d}",
                "query_text": f"Calculate {pct}% of {base}.",
                "expected_category": "CALCULATION",
                "expected_capability": "calculator",
                "expected_answer": f"{val:g}",
                "evaluation_criteria": {"expected_numbers": [val]},
                "expected_constraints": {"requires_calculation": True},
                "evaluation_notes": "Percentage computation validated by calculator tool.",
            }
        )

    # 10 financial interest calculations (compound & simple)
    fin_cases = [
        ("compound", 50000, 8, 3),
        ("compound", 10000, 10, 2),
        ("compound", 25000, 6, 4),
        ("compound", 100000, 5, 3),
        ("compound", 80000, 7, 2),
        ("simple", 20000, 6, 3),
        ("simple", 50000, 8, 2),
        ("simple", 15000, 10, 4),
        ("simple", 40000, 5, 5),
        ("simple", 75000, 12, 2),
    ]
    for k, (kind, p, r, t) in enumerate(fin_cases, start=26):
        if kind == "compound":
            amt = round(p * ((1 + r / 100.0) ** t), 2)
            interest = round(amt - p, 2)
            text = f"Calculate compound interest on {p} at {r}% for {t} years."
        else:
            interest = round(p * (r / 100.0) * t, 2)
            amt = round(p + interest, 2)
            text = f"Calculate simple interest on {p} at {r}% for {t} years."
        queries.append(
            {
                "query_id": f"CALC-{k:03d}",
                "query_text": text,
                "expected_category": "CALCULATION",
                "expected_capability": "calculator",
                "expected_answer": f"Interest={interest:.2f}, Total={amt:.2f}",
                "evaluation_criteria": {"expected_numbers": [interest]},
                "expected_constraints": {"requires_calculation": True},
                "evaluation_notes": f"Deterministic {kind} interest calculation.",
            }
        )
    return queries


def _build_document_queries() -> list[dict[str, Any]]:
    docs = [
        ("financial_q3.txt", "In Q3 FY2026, Meridian Cloud reported total revenue of $18.4 million and net profit of $3.2 million. Inference expenditure fell by 38% after deploying adaptive model routing.", "What is the revenue mentioned in the uploaded financial report?", "$18.4 million", ["18.4"]),
        ("security_policy.txt", "Corporate Security Policy v4: Passwords must be at least 14 characters. Multi-factor authentication is mandatory for all production SSH and admin consoles. API keys must rotate every 90 days.", "According to the uploaded security policy, how often must API keys rotate?", "Every 90 days", ["90"]),
        ("hr_handbook.txt", "Employee Benefits: Full-time staff receive 24 days of annual paid leave and an annual learning budget of $1,500. Core collaboration hours are 10:00 AM to 3:00 PM UTC.", "What is the annual learning budget mentioned in the HR document?", "$1,500", ["1,500", "1500"]),
        ("sla_contract.txt", "Enterprise SLA Terms: Service uptime commitment is 99.95% monthly. Priority-1 incident response time is 15 minutes, with root-cause postmortems delivered within 48 hours.", "What is the Priority-1 incident response time in the attached SLA document?", "15 minutes", ["15"]),
        ("architecture_memo.txt", "NeuroRoute Architecture Memo: The vector store uses FAISS IndexFlatIP with 384-dimensional normalized embeddings from all-MiniLM-L6-v2 and stores traces in SQLite.", "Which vector index does the architecture memo specify?", "FAISS IndexFlatIP", ["FAISS", "IndexFlatIP"]),
        ("release_notes.txt", "Release 2.4 Changelog: Added PDF upload parsing up to 5 MB, bounded escalation retries to max 2 attempts, and introduced P95 latency tracking.", "What is the maximum PDF upload size in the release notes?", "5 MB", ["5 MB", "5"]),
        ("clinical_summary.txt", "Trial Cohort B Summary: 420 participants completed the 12-week study. Adverse events occurred in 3.1% of the treatment arm compared with 2.9% in placebo.", "How many participants completed the Trial Cohort B study?", "420 participants", ["420"]),
        ("supply_chain.txt", "Logistics Report: Port transit delays in Rotterdam averaged 4.2 days in October, prompting a 30% inventory buffer increase for European distribution hubs.", "What was the average port transit delay in Rotterdam according to the report?", "4.2 days", ["4.2"]),
    ]
    queries = []
    for i in range(40):
        fname, content, q_text, exp, kws = docs[i % len(docs)]
        suffix = "" if i < len(docs) else f" (Batch item {i + 1})"
        queries.append(
            {
                "query_id": f"RAG-{i + 1:03d}",
                "query_text": f"{q_text}{suffix}",
                "expected_category": "DOCUMENT_RETRIEVAL",
                "expected_capability": "rag_pipeline",
                "expected_answer": exp,
                "evaluation_criteria": {"required_keywords": [kws[0]]},
                "expected_constraints": {"requires_retrieval": True},
                "evaluation_notes": "Source-grounded document retrieval query.",
                "attachments": [{"filename": fname, "content": content}],
            }
        )
    return queries


def _build_complex_reasoning_queries() -> list[dict[str, Any]]:
    prompts = [
        ("Compare the limitations of modular monoliths versus microservices for an early-stage AI startup and recommend a strategy.", ["monolith", "microservices", "latency"]),
        ("Analyze the trade-offs between always invoking a frontier reasoning model versus dynamically routing queries across lightweight and capable models.", ["cost", "latency", "routing"]),
        ("Evaluate how confidence calibration differs from heuristic confidence scoring in LLM pipelines and why uncalibrated scores can mislead escalation.", ["heuristic", "calibrated", "escalation"]),
        ("Compare rule-based query classifiers with trained TF-IDF or transformer classifiers in terms of latency, maintainability, and cold-start behavior.", ["latency", "classifier", "training"]),
        ("Analyze why relying solely on LLM self-reported confidence is risky and design a multi-signal verification strategy for RAG and math tasks.", ["grounding", "verification", "calculator"]),
        ("Compare exact vector search (FAISS IndexFlatIP) with approximate nearest neighbor indexes (HNSW/IVF) for small vs million-scale document corpora.", ["FAISS", "accuracy", "scale"]),
        ("Evaluate the risks of unbounded escalation loops in adaptive inference engines and explain how budget constraints prevent runaway API spend.", ["budget", "retry", "escalation"]),
        ("Compare fixed-pipeline baselines against adaptive routing systems across P95 latency, cost per query, and tail failure modes.", ["P95", "cost", "baseline"]),
        ("Analyze the trade-offs between deterministic AST math evaluation and LLM-generated arithmetic for financial calculations.", ["deterministic", "accuracy", "AST"]),
    ]
    queries = []
    for i in range(45):
        text, kws = prompts[i % len(prompts)]
        variant = "" if i < len(prompts) else f" Focus on scenario #{i + 1}."
        queries.append(
            {
                "query_id": f"COMPLEX-{i + 1:03d}",
                "query_text": f"{text}{variant}",
                "expected_category": "COMPLEX_REASONING",
                "expected_capability": "advanced_llm",
                "expected_answer": f"Structured trade-off analysis addressing {', '.join(kws)}.",
                "evaluation_criteria": {"required_keywords": kws[:2]},
                "expected_constraints": {"requires_verification": True},
                "evaluation_notes": "Multi-factor analysis requiring stronger reasoning capability.",
            }
        )
    return queries


def _build_verification_queries() -> list[dict[str, Any]]:
    prompts = [
        ("Verify whether the Pythagorean theorem applies to non-right triangles and explain the Law of Cosines correction.", ["right", "Cosines"]),
        ("Double check whether HTTP GET requests should be used to mutate server state in REST APIs and explain idempotency.", ["GET", "idempotent"]),
        ("Confirm whether SQLite supports foreign key constraints by default or requires PRAGMA foreign_keys = ON.", ["PRAGMA", "foreign_keys"]),
        ("Verify whether SHA-256 is an encryption algorithm or a cryptographic hash function and explain the difference.", ["hash", "irreversible"]),
        ("Fact check whether Python's built-in eval() is safe to run on untrusted user math input.", ["unsafe", "AST"]),
    ]
    queries = []
    for i in range(20):
        text, kws = prompts[i % len(prompts)]
        variant = "" if i < len(prompts) else f" (Verification check #{i + 1})"
        queries.append(
            {
                "query_id": f"VERIFY-{i + 1:03d}",
                "query_text": f"{text}{variant}",
                "expected_category": "VERIFICATION_REQUIRED",
                "expected_capability": "verifier",
                "expected_answer": f"Verified explanation covering {', '.join(kws)}.",
                "evaluation_criteria": {"required_keywords": [kws[0]]},
                "expected_constraints": {"requires_verification": True},
                "evaluation_notes": "Explicit verification request.",
            }
        )
    return queries


def build_application_dataset() -> dict[str, Any]:
    queries = (
        _build_simple_queries()
        + _build_calculation_queries()
        + _build_document_queries()
        + _build_complex_reasoning_queries()
        + _build_verification_queries()
    )
    counts: dict[str, int] = {}
    for q in queries:
        cat = q["expected_category"]
        counts[cat] = counts.get(cat, 0) + 1
    return {
        "dataset_name": "neuroroute_application_eval_v1",
        "total_queries": len(queries),
        "category_counts": counts,
        "queries": queries,
    }


def extract_llmrouterbench_subset(source_path: Path, out_path: Path, subset_size: int = 1000) -> dict[str, Any]:
    """Inspect and extract a small subset from a locally downloaded LLMRouterBench file."""
    if not source_path.exists():
        raise FileNotFoundError(f"LLMRouterBench source file not found: {source_path}")

    records: list[dict[str, Any]] = []
    suffix = source_path.suffix.lower()
    if suffix == ".jsonl":
        with source_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    records.append(json.loads(line))
                    if len(records) >= subset_size:
                        break
    elif suffix == ".json":
        with source_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        items = raw if isinstance(raw, list) else raw.get("records") or raw.get("data") or []
        records = items[:subset_size]
    else:
        import pandas as pd

        df = pd.read_parquet(source_path) if suffix == ".parquet" else pd.read_csv(source_path)
        records = df.head(subset_size).to_dict(orient="records")

    observed_fields = sorted({k for r in records[:20] for k in r.keys()})
    payload = {
        "source": str(source_path),
        "record_count": len(records),
        "observed_fields": observed_fields,
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare NeuroRoute evaluation datasets.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--llmrouterbench-path", type=Path, default=None)
    parser.add_argument("--subset-size", type=int, default=1000)
    args = parser.parse_args()

    dataset = build_application_dataset()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        json.dump(dataset, fh, indent=2)
    print(f"Wrote {dataset['total_queries']} queries to {args.out}: {dataset['category_counts']}")

    if args.llmrouterbench_path:
        sub_out = BASE_DIR / "datasets" / "llmrouterbench_subset.json"
        sub = extract_llmrouterbench_subset(args.llmrouterbench_path, sub_out, args.subset_size)
        print(f"Extracted {sub['record_count']} LLMRouterBench records (fields={sub['observed_fields']}) to {sub_out}")


if __name__ == "__main__":
    main()
