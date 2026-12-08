"""Offline regression checks for phase contracts."""

import json
from pathlib import Path
import sqlite3

import pytest

from backend.app import create_app
from backend.components.registry import ComponentRegistry
from backend.core.classifier import ComplexityEstimator
from backend.core.correction import build_correction_context
from backend.core.router import DynamicRouter
from backend.core.routing_model import load_classifier
from backend.database.db import SCHEMA_SQL, DatabaseManager
from backend.database.models import RequestRecord, ResponseRecord
from backend.database.repositories import RequestRepository
from backend.services.benchmark_service import evaluate_answer_correctness
from scripts.run_benchmark import OfflineProvider
from scripts.demo_offline import DemoProvider
from scripts.train_router import prepare_splits


def test_correction_budget_counts_json_escaping():
    context = build_correction_context(
        previous_candidate_id="cand-1", previous_answer="opening" + ('"\\' * 2000) + "conclusion",
        verification_status="failed", confidence_score=float("inf"),
        verifier_metadata={"issues": ['Missing required "' + "\\" * 300],
                           "signals": {"math_match": False, "query_term_coverage": 10**500}},
    )
    payload = {key: context.to_dict()[key] for key in (
        "previous_answer", "verification_issues", "verification_signals",
    )}
    assert len(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)) <= 3000
    assert context.previous_answer.endswith("conclusion")
    assert context.answer_truncated and context.confidence_score == 0
    assert "query_term_coverage" not in context.verification_signals


@pytest.mark.parametrize("line", [
    "preferred_pipeline: [invented]",
    "preferred_pipeline: [advanced_llm, fast_llm]",
    "preferred_pipeline: [fast_llm, calculator]",
    "preferred_pipeline: [verifier, verifier]",
    "max_corrective_attempts: true",
    "max_escalations: -1",
    "verification_strategy: unsupported",
])
def test_bad_routing_policy_fails_at_load(tmp_path, line):
    path = tmp_path / "policy.yaml"
    path.write_text(f"routing:\n  SIMPLE:\n    {line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SIMPLE"):
        DynamicRouter(ComponentRegistry({}), path)


def test_routing_preference_and_missing_source(tmp_path, temp_config):
    registry = ComponentRegistry.from_config(temp_config, OfflineProvider())
    path = tmp_path / "policy.yaml"
    path.write_text("routing:\n  SIMPLE:\n    preferred_pipeline: [advanced_llm]\n"
                    "    verification_strategy: none\n", encoding="utf-8")
    router = DynamicRouter(registry, path)
    estimator = ComplexityEstimator()
    assert router.route(estimator.estimate("Name an ocean.")).pipeline == ["advanced_llm"]
    assert router.route(estimator.estimate("Summarize the attached report.")).resource_error == "missing_attachment"
    architecture = estimator.estimate("Design a university document archive and compare privacy trade-offs.")
    assert architecture.query_type == "COMPLEX_REASONING"
    assert "rag_pipeline" not in router.route(architecture).pipeline
    registry._components.pop("advanced_llm")
    baseline = router.route(estimator.estimate("Name an ocean."), force_baseline=True)
    assert not baseline.pipeline and baseline.resource_error == "baseline_unavailable"


def test_routing_model_and_group_split(tmp_path):
    split = prepare_splits()
    assert split == prepare_splits()
    assert [len(rows) for rows in split.values()] == [70, 10, 20]
    groups = [{row["family"] for row in rows} for rows in split.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    artifact = Path(__file__).resolve().parents[2] / "models" / "routing_model.json"
    hybrid = load_classifier("hybrid", artifact)
    assert hybrid._sklearn_pipeline is not None
    result = hybrid.estimate("Summarize the attached report.")
    assert result.requires_retrieval and result.requires_verification
    assert "prediction_score" in result.features
    assert hybrid.estimate("Summarize the attached report.").to_dict() == result.to_dict()
    for contents in ("invalid JSON", '{"manifest":{"schema":2}}'):
        corrupted = tmp_path / "corrupt.json"
        corrupted.write_text(contents, encoding="utf-8")
        fallback = load_classifier("hybrid", corrupted).estimate("Name a planet.")
        assert fallback.query_type == "SIMPLE" and fallback.features["prediction_abstention"] == "model_unavailable"


def test_mock_api_trace_and_missing_source(temp_config):
    app = create_app(temp_config, provider_override=OfflineProvider())
    app.extensions["neuroroute_components"].get("rag_pipeline").prefer_sentence_transformers = False
    client = app.test_client()
    assert client.get("/api/health").status_code == 200
    response = client.post("/api/query", json={
        "query": "Summarize the attached report.",
        "attachments": [{"filename": "orion.txt", "content": "ORION_PRIVATE_FIXTURE specific milestone on Monday."}],
    })
    assert response.status_code == 200
    result = response.get_json()
    assert result["final_error"] is None and result["assessment"]
    ids = [step["metadata"]["invocation_id"] for step in result["executions"]]
    assert len(ids) == len(set(ids))
    assert not result["cost_complete"]
    history = client.get(f"/api/requests/{result['request_id']}").get_json()
    assert history["response"]["attempt_trace"] == result["attempt_trace"]
    assert "ORION_PRIVATE_FIXTURE" not in json.dumps(history)
    missing = client.post("/api/query", json={"query": "Summarize the attached report."}).get_json()
    assert missing["final_error"]["code"] == "missing_attachment"
    saved = client.get(f"/api/requests/{missing['request_id']}").get_json()
    assert saved["response"]["final_error"] == missing["final_error"]


def test_response_details_migration_preserves_legacy_rows(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as connection:
        connection.executescript(SCHEMA_SQL.replace("    details_json TEXT,\n", ""))
        connection.execute("INSERT INTO requests (id, query, created_at, status) VALUES ('old', 'query', 'date', 'completed')")
        connection.execute("INSERT INTO responses (id, request_id, final_answer, route_json) VALUES ('response', 'old', 'answer', '[]')")
    db = DatabaseManager(str(path))
    db.initialize()
    db.initialize()
    repository = RequestRepository(db)
    assert repository.get_request_trace("old")["response"]["final_answer"] == "answer"
    repository.save_request_trace(
        RequestRecord("new", "query", "date", "failed"), [],
        ResponseRecord("new-response", "new", None, None, "failed", details_json='{"attempt_trace":[]}'),
    )
    assert repository.get_request_trace("new")["response"]["attempt_trace"] == []


def test_recovered_model_failure_and_unresolved_tool_failure(temp_config):
    app = create_app(temp_config, provider_override=DemoProvider(temp_config.gemini_advanced_model))
    client = app.test_client()
    result = client.post("/api/query", json={
        "query": "Design a provider recovery strategy and compare architectural trade-offs.",
    }).get_json()
    assert result["status"] == "completed" and result["error"] is None and result["final_error"] is None
    assert any(warning["code"] == "timeout" for warning in result["execution_warnings"])
    assert result["candidate_selection"]["selected_model_tier"] == "fast_llm"
    assert len(result["attempt_trace"]) == 2
    app.extensions["neuroroute_components"].get("rag_pipeline").prefer_sentence_transformers = False
    failed = client.post("/api/query", json={
        "query": "Summarize the attached report.",
        "attachments": [{"filename": "empty.txt", "content": " "}],
    }).get_json()
    assert failed["final_error"]["code"] == "missing_required_evidence"
    assert failed["terminal_decision"]["category"] == "required_resource"
    assert not any(record["component_name"] in {"fast_llm", "advanced_llm"} and
                   record["metadata"].get("invocation_id") for record in failed["executions"])


@pytest.mark.parametrize(("answer", "expected"), [("120", 0), ("12", 1), ("12 + 99", 0), ("−12", 0)])
def test_benchmark_exact_numeric_oracle(answer, expected):
    score, method = evaluate_answer_correctness(
        query_item={"evaluation_criteria": {"expected_numbers": [12]}}, actual_answer=answer, status="completed",
    )
    assert (score, method) == (expected, "exact_numeric_set")
