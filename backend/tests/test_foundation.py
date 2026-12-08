"""Phase 1 tests: config, database initialization, and health endpoint."""

from __future__ import annotations

from backend.app import create_app
from backend.config import Config


def test_health_endpoint_and_db_init(tmp_path):
    db_file = tmp_path / "test_neuro.db"
    cfg = Config(database_url=f"sqlite:///{db_file}", gemini_api_key="")
    app = create_app(cfg)
    client = app.test_client()

    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["database"]["connected"] is True
    assert data["provider"]["name"] == "gemini"
    assert data["provider"]["api_key_configured"] is False
