"""Phase 3 & 4 tests: classification, dynamic routing, confidence, escalation, and execution trace."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from backend.components.registry import ComponentRegistry
from backend.config import Config
from backend.core.classifier import ComplexityEstimator
from backend.core.execution_manager import ExecutionManager
from backend.core.router import DynamicRouter
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository
from backend.providers.gemini_provider import GeminiProvider
from backend.services.cost_tracker import CostTracker


def _build_test_manager(tmp_path, response_fn):
    db_file = tmp_path / "exec_test.db"
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    policy_path = Path(__file__).resolve().parent.parent / "routing_policy.yaml"
    cfg = Config(
        database_url=f"sqlite:///{db_file}",
        gemini_api_key="test-key",
        gemini_fast_model="gemini-3.5-flash-lite",
        gemini_advanced_model="gemini-4-hydrogen",
        pricing_config_path=pricing_path,
        routing_policy_path=policy_path,
    )
    db = DatabaseManager(cfg.sqlite_path)
    db.initialize()
    repo = RequestRepository(db)
    tracker = CostTracker(pricing_path)

    class FakeInteractions:
        def create(self, **kwargs):
            text, in_tok, out_tok = response_fn(kwargs["model"], kwargs["input"])
            return SimpleNamespace(
                id="fake_id",
                status="completed",
                output_text=text,
                usage=SimpleNamespace(
                    total_input_tokens=in_tok,
                    total_output_tokens=out_tok,
                    total_tokens=in_tok + out_tok,
                ),
            )

    provider = GeminiProvider(
        api_key="test-key",
        cost_tracker=tracker,
        client=SimpleNamespace(interactions=FakeInteractions()),
    )
    registry = ComponentRegistry.from_config(cfg, provider)
    # Use offline TF-IDF fallback in unit test for deterministic fast retrieval
    registry.get("rag_pipeline").prefer_sentence_transformers = False
    manager = ExecutionManager(config=cfg, registry=registry, repository=repo)
    return manager, repo, registry


def test_classifier_distinguishes_query_categories():
    est = ComplexityEstimator()
    simple = est.estimate("What is supervised learning?")
    assert simple.query_type == "SIMPLE"
    assert not simple.requires_calculation
    assert not simple.requires_retrieval

    calc = est.estimate("Calculate compound interest on 50000 at 8% for 3 years.")
    assert calc.query_type == "CALCULATION"
    assert calc.requires_calculation

    rag = est.estimate(
        "What is the revenue mentioned in the uploaded financial report?",
        attachments=[{"filename": "report.txt", "content": "Revenue was $14M"}],
    )
    assert rag.query_type == "DOCUMENT_RETRIEVAL"
    assert rag.requires_retrieval

    complex_q = est.estimate(
        "Compare the limitations of these two methodologies and evaluate which strategy is better."
    )
    assert complex_q.query_type == "COMPLEX_REASONING"
    assert complex_q.complexity_score > simple.complexity_score


def test_dynamic_routing_paths(tmp_path):
    manager, _repo, registry = _build_test_manager(tmp_path, lambda m, p: ("Answer", 10, 5))
    router = DynamicRouter(registry=registry, policy_path=manager.config.routing_policy_path)
    est = ComplexityEstimator()

    r_simple = router.route(est.estimate("What is supervised learning?"))
    assert "fast_llm" in r_simple.pipeline
    assert "advanced_llm" not in r_simple.pipeline

    r_calc = router.route(est.estimate("What is 25 * 14?"))
    assert r_calc.pipeline[0] == "calculator"

    r_complex = router.route(
        est.estimate("Compare the limitations of microservices vs modular monoliths and recommend one.")
    )
    assert "advanced_llm" in r_complex.pipeline


def test_execution_escalation_when_fast_llm_fails_verification(tmp_path):
    calls: list[str] = []

    def respond(model: str, prompt: str):
        calls.append(model)
        if "strict factual and completeness verifier" in prompt or "Evaluate whether the candidate answer" in prompt:
            return ("PASS: Looks consistent.", 20, 5)
        if model == "gemini-3.5-flash-lite":
            # Intentionally wrong number to trigger verification failure & escalation
            return ("15% of 2400 is roughly 999.", 40, 12)
        return ("15% of 2400 is exactly 360.", 60, 15)

    manager, repo, _reg = _build_test_manager(tmp_path, respond)
    res = manager.execute_query(query="What is 15% of 2400?")

    assert res["status"] == "completed"
    assert res["escalation_count"] == 1
    assert "360" in res["answer"]
    assert res["verification"] == "passed"
    assert "fast_llm" in res["route"]
    assert "advanced_llm" in res["route"]

    # Verify persistence in SQLite
    trace = repo.get_request_trace(res["request_id"])
    assert trace is not None
    assert trace["request"]["query_type"] == "CALCULATION"
    assert len(trace["executions"]) >= 4
    assert trace["response"]["escalation_count"] == 1


def test_calculator_works_even_when_llm_credentials_missing(tmp_path):
    db_file = tmp_path / "no_key.db"
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    cfg = Config(database_url=f"sqlite:///{db_file}", gemini_api_key="", pricing_config_path=pricing_path)
    db = DatabaseManager(cfg.sqlite_path)
    db.initialize()
    repo = RequestRepository(db)
    tracker = CostTracker(pricing_path)
    provider = GeminiProvider(api_key="", cost_tracker=tracker)
    registry = ComponentRegistry.from_config(cfg, provider)
    manager = ExecutionManager(config=cfg, registry=registry, repository=repo)

    res = manager.execute_query(query="What is 125 * 8?")
    assert res["status"] == "completed"
    assert "1000" in res["answer"]
    assert res["route"] == ["calculator", "verifier"]
    assert res["estimated_cost"] == 0.0

def test_classifier_conceptual_document_reference():
    est = ComplexityEstimator()

    result = est.estimate(
        "Design an AI architecture using document "
        "retrieval and explain the trade-offs."
    )

    assert result.query_type == "COMPLEX_REASONING"
    assert not result.requires_retrieval
    assert not result.requires_calculation
    assert result.requires_verification
    assert result.features["references_document"]
    assert not result.features["explicit_retrieval_intent"]


def test_classifier_explicit_retrieval_without_attachment():
    est = ComplexityEstimator()

    result = est.estimate(
        "According to the attached report, "
        "what was the total revenue?"
    )

    assert result.query_type == "DOCUMENT_RETRIEVAL"
    assert result.requires_retrieval
    assert result.requires_verification
    assert not result.features["has_attachments"]
    assert result.features["explicit_retrieval_intent"]


def test_classifier_attachment_without_document_keywords():
    est = ComplexityEstimator()

    result = est.estimate(
        "Who manages Project Orion?",
        attachments=[
            {
                "filename": "project_orion.txt",
                "content": "Sarah Mitchell manages Project Orion.",
            }
        ],
    )

    assert result.query_type == "DOCUMENT_RETRIEVAL"
    assert result.requires_retrieval
    assert result.features["has_attachments"]
    assert not result.features["references_document"]
    assert not result.features["explicit_retrieval_intent"]


def test_classifier_university_architecture_regression():
    est = ComplexityEstimator()

    query = """A university wants to build an AI-powered student support system. It has three requirements:
1. Student personal and academic records must remain private.
2. The system should answer routine questions quickly and cheaply.
3. Complex questions involving academic regulations, multiple policies, or conflicting information must receive more careful analysis.
Design an AI inference architecture for this system. Explain:
- Which queries should use a fast model and which should use a more capable model.
- When document retrieval should be used.
- How the system should detect low-confidence or conflicting answers.
- How the system should escalate difficult queries.
- How the system should balance privacy, latency, and cost.
Give a practical architecture and explain the trade-offs."""

    result = est.estimate(query)

    assert result.query_type == "COMPLEX_REASONING"
    assert not result.requires_retrieval
    assert not result.requires_calculation
    assert result.requires_verification
    assert not result.features["explicit_retrieval_intent"]


def test_classifier_verification_required():
    est = ComplexityEstimator()

    result = est.estimate(
        "Verify whether this statement is accurate: "
        "The Earth revolves around the Sun."
    )

    assert result.query_type == "VERIFICATION_REQUIRED"
    assert result.requires_verification
    assert not result.requires_retrieval
    assert not result.requires_calculation


def test_classifier_simple_document_concepts():
    est = ComplexityEstimator()

    queries = [
        "What is a PDF document?",
        "What is a research paper?",
        "Explain how document retrieval works.",
    ]

    for query in queries:
        result = est.estimate(query)

        assert result.query_type == "SIMPLE", query
        assert not result.requires_retrieval, query
        assert not result.features["explicit_retrieval_intent"], query
        
