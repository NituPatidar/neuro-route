"""Phase 5 tests: REST API endpoints, validation, analytics, and benchmark comparison."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

from backend.app import create_app
from backend.config import Config
from backend.providers.gemini_provider import GeminiProvider
from backend.services.cost_tracker import CostTracker


def _make_test_app(tmp_path, api_key: str = "test-key", token: str = ""):
    db_file = tmp_path / "api_test.db"
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    policy_path = Path(__file__).resolve().parent.parent / "routing_policy.yaml"
    cfg = Config(
        database_url=f"sqlite:///{db_file}",
        gemini_api_key=api_key,
        gemini_fast_model="gemini-3.5-flash-lite",
        gemini_advanced_model="gemini-4-hydrogen",
        pricing_config_path=pricing_path,
        routing_policy_path=policy_path,
        benchmark_api_token=token,
    )
    tracker = CostTracker(pricing_path)

    class FakeInteractions:
        def create(self, **kwargs):
            prompt = kwargs["input"]
            model = kwargs["model"]
            if "strict factual and completeness verifier" in prompt or "Evaluate whether the candidate answer" in prompt:
                text = "PASS: Grounded and complete."
            elif "15%" in prompt or "360" in prompt:
                text = "15% of 2400 is 360."
            elif "14.2 million" in prompt:
                text = "The uploaded financial report states revenue reached $14.2 million."
            elif "supervised learning" in prompt.lower():
                text = "Supervised learning trains models using labeled input-output data pairs."
            else:
                text = f"Analyzed response from {model}: modular monoliths reduce latency and overhead compared to microservices."
            in_tok = 45 if "fast" in model or "lite" in model else 120
            out_tok = 20 if "fast" in model or "lite" in model else 80
            return SimpleNamespace(
                id="fake_int",
                status="completed",
                output_text=text,
                usage=SimpleNamespace(
                    total_input_tokens=in_tok,
                    total_output_tokens=out_tok,
                    total_tokens=in_tok + out_tok,
                ),
            )

    provider = (
        GeminiProvider(
            api_key=api_key,
            cost_tracker=tracker,
            client=SimpleNamespace(interactions=FakeInteractions()),
        )
        if api_key
        else GeminiProvider(api_key="", cost_tracker=tracker)
    )
    app = create_app(cfg, provider_override=provider)
    app.extensions["neuroroute_components"].get("rag_pipeline").prefer_sentence_transformers = False
    return app


def test_delete_chat_removes_history_response_and_execution_rows(tmp_path):
    app = _make_test_app(tmp_path)
    client = app.test_client()
    first = client.post("/api/query", json={"query": "What is supervised learning?"}).get_json()["request_id"]
    second = client.post("/api/query", json={"query": "What is 15% of 2400?"}).get_json()["request_id"]
    url = f"/api/requests/{first}"

    assert client.delete(url, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get(url).status_code == 200
    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    assert [item["id"] for item in client.get("/api/requests").get_json()["requests"]] == [second]
    assert client.get("/api/analytics").get_json()["request_count"] == 1

    with app.extensions["neuroroute_db"].connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM responses WHERE request_id = ?", (first,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM executions WHERE request_id = ?", (first,)).fetchone()[0] == 0


def test_remove_one_saved_attachment_preserves_the_answer_and_trace(tmp_path):
    app = _make_test_app(tmp_path)
    client = app.test_client()
    initial = client.post("/api/query", json={
        "query": "According to the uploaded financial report, what revenue was recorded?",
        "attachments": [
            {"filename": "report.txt", "content": "Annual report: revenue reached $14.2 million in FY2026."},
            {"filename": "report.txt", "content": "Appendix: all figures are in US dollars."},
            {"filename": "notes.txt", "content": "FY2026 reporting notes."},
        ],
    })
    assert initial.status_code == 200
    names = initial.get_json()["attachments"]
    assert names == ["report.txt", "report.txt", "notes.txt"]
    url = f"/api/requests/{initial.get_json()['request_id']}"
    before = client.get(url).get_json()
    removed = client.delete(f"{url}/attachments/1", json={"attachments": names})
    assert removed.status_code == 200
    assert removed.get_json()["attachments"] == ["report.txt", "notes.txt"]
    stale = client.delete(f"{url}/attachments/1", json={"attachments": names})
    assert stale.status_code == 409
    assert stale.get_json()["attachments"] == ["report.txt", "notes.txt"]
    assert client.delete(f"{url}/attachments/3", json={"attachments": names}).status_code == 400

    after = client.get(url).get_json()
    assert after["request"]["attachments"] == ["report.txt", "notes.txt"]
    assert after["response"] == before["response"]
    assert after["executions"] == before["executions"]


def test_query_history_trace_and_analytics_endpoints(tmp_path):
    app = _make_test_app(tmp_path)
    client = app.test_client()

    # 1. Empty and invalid queries
    empty_resp = client.post("/api/query", json={"query": "   "})
    assert empty_resp.status_code == 400

    bad_json = client.post("/api/query", data="not json", content_type="text/plain")
    assert bad_json.status_code == 400

    # 2. Simple query
    r1 = client.post("/api/query", json={"query": "What is supervised learning?"})
    assert r1.status_code == 200
    d1 = r1.get_json()
    assert d1["query_type"] == "SIMPLE"
    assert "fast_llm" in d1["route"]
    assert d1["estimated_cost"] > 0

    # 3. Multipart upload RAG query
    data = {
        "query": "What is the revenue in the uploaded financial report?",
        "files": (io.BytesIO(b"Annual report: revenue reached $14.2 million in FY2026."), "report.txt"),
    }
    r2 = client.post("/api/query", data=data, content_type="multipart/form-data")
    assert r2.status_code == 200
    d2 = r2.get_json()
    assert d2["query_type"] == "DOCUMENT_RETRIEVAL"
    assert "rag_pipeline" in d2["route"]
    assert "14.2 million" in d2["answer"]

    # 4. Unsupported file extension rejected cleanly
    bad_file = {
        "query": "Read this script",
        "files": (io.BytesIO(b"print(1)"), "evil.exe"),
    }
    r_bad = client.post("/api/query", data=bad_file, content_type="multipart/form-data")
    assert r_bad.status_code == 400

    # 5. Request list and single trace
    hist = client.get("/api/requests").get_json()
    assert hist["count"] == 2

    trace = client.get(f"/api/requests/{d2['request_id']}").get_json()
    assert trace["request"]["id"] == d2["request_id"]
    assert len(trace["executions"]) >= 2

    missing = client.get("/api/requests/non-existent-id")
    assert missing.status_code == 404

    # 6. Analytics endpoint
    analytics = client.get("/api/analytics").get_json()
    assert analytics["request_count"] == 2
    assert analytics["completed_count"] == 2
    assert analytics["average_latency_ms"] >= 0
    assert analytics["total_cost"] > 0
    assert len(analytics["model_usage"]) >= 2


def test_benchmark_run_protection_and_comparison(tmp_path):
    app = _make_test_app(tmp_path, token="secret-bench-token")
    client = app.test_client()

    unauth = client.post("/api/benchmark/run", json={"limit": 3})
    assert unauth.status_code == 401

    bad_limit = client.post(
        "/api/benchmark/run",
        json={"limit": 100},
        headers={"X-Benchmark-Token": "secret-bench-token"},
    )
    assert bad_limit.status_code == 400

    ok = client.post(
        "/api/benchmark/run",
        json={"limit": 4},
        headers={"X-Benchmark-Token": "secret-bench-token"},
    )
    assert ok.status_code == 200
    bench = ok.get_json()
    assert "baseline" in bench["summary"]
    assert "adaptive" in bench["summary"]
    assert bench["summary"]["baseline"]["total_queries"] == 4
    assert bench["summary"]["adaptive"]["total_queries"] == 4

    fetched = client.get("/api/benchmark/results").get_json()
    assert fetched["benchmark_id"] == bench["benchmark_id"]
