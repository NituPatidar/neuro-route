"""Phase 7 validation tests: retries, max escalations, DB failure, missing key, retrieval failure."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from backend.app import create_app
from backend.components.registry import ComponentRegistry
from backend.config import Config
from backend.core.execution_manager import ExecutionManager
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository
from backend.providers.gemini_provider import GeminiProvider
from backend.services.cost_tracker import CostTracker
from backend.utils.validators import ValidationError, extract_text_from_upload


def test_max_retry_and_bounded_escalation_on_persistent_provider_failure(tmp_path):
    db_file = tmp_path / "retry_test.db"
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    policy_path = Path(__file__).resolve().parent.parent / "routing_policy.yaml"
    cfg = Config(
        database_url=f"sqlite:///{db_file}",
        gemini_api_key="test-key",
        gemini_fast_model="gemini-3.5-flash-lite",
        gemini_advanced_model="gemini-4-hydrogen",
        pricing_config_path=pricing_path,
        routing_policy_path=policy_path,
        max_retries=1,
        max_escalations=1,
    )
    db = DatabaseManager(cfg.sqlite_path)
    db.initialize()
    repo = RequestRepository(db)
    tracker = CostTracker(pricing_path)

    call_count = 0

    class FailingInteractions:
        def create(self, **kwargs):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED rate limit")

    provider = GeminiProvider(
        api_key="test-key",
        cost_tracker=tracker,
        client=SimpleNamespace(interactions=FailingInteractions()),
    )
    registry = ComponentRegistry.from_config(cfg, provider)
    manager = ExecutionManager(config=cfg, registry=registry, repository=repo)

    res = manager.execute_query(query="What is supervised learning?")
    assert res["status"] == "failed"
    assert res["retry_count"] == 1
    assert res["escalation_count"] == 1
    assert "Unable to complete" in res["answer"]
    assert call_count >= 2


def test_empty_document_retrieval_failure_and_upload_limits(tmp_path):
    db_file = tmp_path / "doc_fail.db"
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    cfg = Config(
        database_url=f"sqlite:///{db_file}",
        gemini_api_key="",
        pricing_config_path=pricing_path,
        max_upload_size_mb=1,
    )
    app = create_app(cfg)
    client = app.test_client()

    # Empty whitespace document fails extraction honestly
    try:
        extract_text_from_upload("empty.txt", b"   \n  ", max_bytes=1024)
        assert False, "Expected ValidationError"
    except ValidationError:
        pass

    # Oversized upload rejected
    try:
        extract_text_from_upload("huge.txt", b"x" * 2048, max_bytes=1024)
        assert False, "Expected ValidationError"
    except ValidationError:
        pass

    # Missing API key on non-calculator query returns 502 with honest error
    resp = client.post("/api/query", json={"query": "What is supervised learning?"})
    assert resp.status_code == 502
    data = resp.get_json()
    assert data["status"] == "failed"
    assert "not configured" in data["error"].lower()


def test_database_failure_reports_unhealthy(tmp_path):
    db_file = tmp_path / "db_fail.db"
    cfg = Config(database_url=f"sqlite:///{db_file}", gemini_api_key="")
    app = create_app(cfg)
    db = app.extensions["neuroroute_db"]
    # Drop a required table to simulate schema/database failure
    with db.connection() as conn:
        conn.execute("DROP TABLE executions;")

    client = app.test_client()
    health = client.get("/api/health")
    assert health.status_code == 503
    data = health.get_json()
    assert data["status"] == "degraded"
    assert data["database"]["connected"] is False
