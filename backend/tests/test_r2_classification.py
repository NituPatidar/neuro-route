"""R2 deterministic calculation intent, resource and prediction regressions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.core.classifier import ComplexityEstimator
from backend.core.execution_manager import ExecutionManager
from backend.core.routing_model import load_classifier
from backend.providers.base import ProviderResponse
from backend.services.benchmark_service import BenchmarkService
from scripts.run_benchmark import offline_registry


DIAGNOSTICS = [
    ("D01", "Evaluate how confidence calibration differs from heuristic confidence scoring in LLM pipelines and why uncalibrated scores can mislead escalation. Focus on scenario #12.", False),
    ("D02", "Evaluate the risks of unbounded escalation loops in adaptive inference engines and explain how budget constraints prevent runaway API spend. Focus on scenario #16.", False),
    ("D03", "Evaluate the risks of unbounded escalation loops in adaptive inference engines and explain how budget constraints prevent runaway API spend.", False),
    ("D04", "Evaluate the impact of artificial intelligence on education in 2025.", False),
    ("D05", "Evaluate the architectural limitations of Python 3.14.", False),
    ("D06", "Explain how tax policy affects startups in 2025.", False),
    ("D07", "Evaluate 25 * 12.", True),
    ("D08", "What is 15% of 2400?", True),
    ("D09", "Calculate compound interest on 100000 at 12% for 6 months.", True),
    ("D10", "What happened on 2025-01-15?", False),
    ("D11", "Explain why children aged 10-12 learn differently.", False),
    ("D12", "Explain how to calculate confidence scores for 5 AI models.", False),
    ("D13", "Calculate the average of 10, 20 and 30.", True),
    ("D14", "What is 12 × 8?", True),
    ("D15", "What is 144 ÷ 12?", True),
    ("D16", "Calculate the average of 10, 20 and 30 using the attached report.", True),
]
AFFECTED_IDS = {f"COMPLEX-{index:03d}" for index in (12, 16, 21, 25, 30, 34, 39, 43)}
ATTACHMENTS = [{"filename": "source.txt", "content_text": "Measured values: 10, 20 and 30."}]


@pytest.mark.parametrize(("case", "query", "required"), DIAGNOSTICS, ids=[row[0] for row in DIAGNOSTICS])
def test_independent_diagnostics(case, query, required):
    mixed = case == "D16"
    result = ComplexityEstimator().estimate(query, ATTACHMENTS if mixed else [])
    assert result.requires_calculation is required
    assert result.requires_retrieval is mixed


@pytest.mark.parametrize(("query", "required"), [
    ("What is 10-12?", True),
    ("Calculate 2025 minus 2020.", True),
    ("Calculate the difference between 2025 and 2020.", True),
    ("On 2025-11-15, what is 6 * 7?", True),
    ("What happened on 01/15/2025?", False),
    ("What is 36/3/2?", True),
    ("Calculate 3.14 * 2.", True),
    ("Explain how compound interest works.", False),
    ("Compare percentage-based and fixed-fee pricing models for 3 companies.", False),
    ("Explain why a 10-12 age range is important in education.", False),
    ("What happens between 10:00-12:00?", False),
    ("Explain the formula and calculate the result for the supplied operands.", True),
    ("Explain how to calculate a percentage, then compute 30% of 50.", True),
    ("Compute the total of 10, 20 and 30.", True),
    ("Calculate the percentage increase from 100 to 125.", True),
])
def test_numerical_context(query, required):
    assert ComplexityEstimator().estimate(query).requires_calculation is required


def test_mixed_document_calculation_and_unavailable_operands(temp_config, temp_repo, monkeypatch):
    manager = ExecutionManager(config=temp_config, registry=offline_registry(temp_config), repository=temp_repo)
    provider = manager.registry.get("fast_llm").provider
    monkeypatch.setattr(provider, "generate", lambda prompt, *, model_name, **kwargs: ProviderResponse(
        "Result: 30. Measured values are listed in the report.", provider.provider_name, model_name, 0,
    ))
    supported = "What is 10 + 20 using the attached report?"
    result = manager.execute_query(query=supported, attachments=ATTACHMENTS, persist=False)
    assert result["status"] == "completed"
    assert result["planned_route"][:2] == ["rag_pipeline", "calculator"]
    assert [step["component_name"] for step in result["executions"] if step["metadata"].get("invocation_id")][:2] == [
        "rag_pipeline", "calculator",
    ]
    unsupported = manager.execute_query(
        query="Calculate the median of 10, 20 and 30 using the attached report.",
        attachments=ATTACHMENTS, persist=False,
    )
    assert unsupported["status"] == "failed"
    assert unsupported["final_error"]["code"] == "missing_required_evidence"
    assert any(step["component_name"] == "calculator" and step["error_code"] == "parse_error"
               and step["metadata"].get("invocation_id") for step in unsupported["executions"])
    assert not any(step["component_name"].endswith("_llm") and step["metadata"].get("invocation_id")
                   for step in unsupported["executions"])

    document_only = "Calculate the average using the attached report."
    classification = manager.classifier.estimate(document_only, ATTACHMENTS)
    assert classification.requires_retrieval and classification.requires_calculation
    assert classification.features["calculation_inputs_source"] == "retrieval"
    missing = manager.execute_query(query=document_only, attachments=ATTACHMENTS, persist=False)
    assert missing["status"] == "failed" and missing["executions"] == []
    assert missing["final_error"]["code"] == "missing_required_evidence"
    assert "operands" in missing["final_error"]["message"]


def test_date_is_not_used_as_calculator_evidence(temp_config, temp_repo):
    manager = ExecutionManager(config=temp_config, registry=offline_registry(temp_config), repository=temp_repo)
    result = manager.execute_query(query="On 2025-11-15, what is 6 * 7?", persist=False)
    calculator = next(step for step in result["executions"] if step["component_name"] == "calculator")
    assert calculator["metadata"]["numeric_result"] == 42
    result = manager.execute_query(query="On 2025-11-15, calculate the median of 10, 20 and 30.", persist=False)
    assert result["status"] == "failed" and result["final_error"]["code"] == "missing_required_evidence"


@pytest.mark.parametrize(("labels", "scores", "reason"), [
    ([], [[]], "invalid_prediction_shape"),
    (["SIMPLE"], [], "invalid_prediction_shape"),
    (["SIMPLE", "COMPLEX_REASONING"], [[1.0]], "invalid_prediction_shape"),
    (["SIMPLE"], [1.0], "invalid_prediction_shape"),
    (["SIMPLE"], [[[1.0]]], "invalid_prediction_shape"),
    (["SIMPLE", "unknown"], [[1.0, 0.0]], "unsupported_label"),
    (["SIMPLE", "SIMPLE"], [[0.5, 0.5]], "duplicate_prediction_labels"),
    (["SIMPLE"], [[float("nan")]], "invalid_prediction_probability"),
    (["SIMPLE"], [[float("inf")]], "invalid_prediction_probability"),
    (["SIMPLE", "COMPLEX_REASONING"], [[-0.1, 1.1]], "invalid_prediction_probability"),
    (["SIMPLE"], [[1.1]], "invalid_prediction_probability"),
    (["SIMPLE"], [[True]], "invalid_prediction_probability"),
    (["SIMPLE"], [[0.4]], "invalid_prediction_probability"),
])
def test_invalid_prediction_falls_back(labels, scores, reason):
    model = SimpleNamespace(classes_=labels, predict_proba=lambda _: scores)
    result = ComplexityEstimator(model, mode="hybrid").estimate("What is 8 × 7?")
    assert result.query_type == "CALCULATION" and result.requires_calculation
    assert result.features["prediction_abstention"] == reason
    assert "prediction_score" not in result.features


def test_prediction_exception_does_not_leak():
    def fail(_):
        raise RuntimeError("private diagnostic")

    estimator = ComplexityEstimator(SimpleNamespace(classes_=["SIMPLE"], predict_proba=fail), mode="ml")
    result = estimator.estimate("Verify whether all prime numbers are odd.")
    assert result.requires_verification and result.query_type == "VERIFICATION_REQUIRED"
    assert result.features["prediction_abstention"] == "prediction_failed"
    assert "private diagnostic" not in json.dumps(result.to_dict())


@pytest.mark.parametrize(("field", "value"), [
    ("margin", -0.01), ("threshold", True), ("margin", float("nan")), ("threshold", "0.7"),
])
def test_bad_prediction_settings(field, value, tmp_path):
    estimator = ComplexityEstimator(SimpleNamespace(classes_=["SIMPLE"], predict_proba=lambda _: [[1.0]]), mode="hybrid")
    setattr(estimator, field, value)
    assert estimator.estimate("Name a planet.").features["prediction_abstention"] == "invalid_prediction_configuration"
    path = Path(__file__).resolve().parents[2] / "models" / "routing_model.json"
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["manifest"][field] = value
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(artifact), encoding="utf-8")
    assert load_classifier("hybrid", invalid).estimate("Name a planet.").features["prediction_abstention"] == "model_unavailable"


@pytest.mark.parametrize("mode", ["rules", "ml", "hybrid"])
def test_modes_preserve_mandatory_capabilities(mode):
    model = SimpleNamespace(classes_=["SIMPLE", "CALCULATION"], predict_proba=lambda _: [[1.0, 0.0]])
    estimator = ComplexityEstimator(model, mode=mode)
    mixed = estimator.estimate("Verify what 10 + 20 is using the attached report.", ATTACHMENTS)
    assert mixed.requires_calculation and mixed.requires_retrieval and mixed.requires_verification
    model.predict_proba = lambda _: [[0.0, 1.0]]
    conceptual = estimator.estimate("Explain how tax policy affects companies in 2025.")
    assert not (conceptual.requires_calculation or conceptual.requires_retrieval or conceptual.requires_verification)
    assert conceptual.query_type != "CALCULATION"


def test_replay_eight_frozen_cases_in_all_four_offline_variants(temp_config, temp_repo):
    rules = ExecutionManager(config=temp_config, registry=offline_registry(temp_config), repository=temp_repo)
    hybrid_config = type(temp_config)(gemini_api_key="", routing_classifier_mode="hybrid")
    hybrid = ExecutionManager(config=hybrid_config, registry=offline_registry(hybrid_config), repository=temp_repo)
    benchmark = BenchmarkService(config=temp_config, execution_manager=rules, repository=temp_repo)
    queries = [item for item in benchmark.load_queries() if item["query_id"] in AFFECTED_IDS]
    assert {item["query_id"] for item in queries} == AFFECTED_IDS
    for query in queries:
        for manager in (rules, hybrid):
            classification = manager.classifier.estimate(query["query_text"])
            assert classification.query_type == "COMPLEX_REASONING" and not classification.requires_calculation
            result = manager.execute_query(query=query["query_text"], persist=False)
            assert all(step["component_name"] != "calculator" for step in result["executions"])
            assert any(step["component_name"] == "advanced_llm" and step["metadata"].get("invocation_id")
                       for step in result["executions"])
    replay = benchmark.run_offline_variants(queries=queries, hybrid_manager=hybrid)
    assert len(replay["rows"]) == 32
    assert all(row["status"] == "completed" and row["category"] == "COMPLEX_REASONING"
               and "calculator" not in row["route"] for row in replay["rows"])
