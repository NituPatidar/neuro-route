"""Phase 2 tests: provider adapters, calculator, RAG pipeline, and verifier."""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

from backend.components.calculator import CalculatorComponent, safe_eval_math
from backend.components.fast_llm import FastLLMComponent
from backend.components.rag_pipeline import RAGPipelineComponent, chunk_text
from backend.components.verifier import VerifierComponent
from backend.providers.base import MissingCredentialsError, ProviderRateLimitError, ProviderTimeoutError
from backend.providers.gemini_provider import GeminiProvider
from backend.services.cost_tracker import CostTracker


def test_calculator_safe_arithmetic_and_interest():
    assert safe_eval_math("2 + 3 * (4 + 1)") == 17.0
    assert safe_eval_math("sqrt(144) + 2^3") == 20.0

    calc = CalculatorComponent()
    res = calc.execute({"query": "Calculate compound interest on ₹50,000 at 8% for 3 years."})
    assert res.status == "completed"
    assert abs(res.metadata["total_amount"] - 62985.60) < 0.05
    assert abs(res.metadata["interest"] - 12985.60) < 0.05

    pct = calc.execute({"query": "What is 15% of 2400?"})
    assert pct.status == "completed"
    assert pct.metadata["numeric_result"] == 360.0


def test_calculator_rejects_arbitrary_code():
    calc = CalculatorComponent()
    res = calc.execute({"query": "__import__('os').system('echo pwned')"})
    assert res.status == "failed"


def test_rag_pipeline_retrieves_relevant_chunks():
    docs = [
        {
            "filename": "report_2026.txt",
            "content": (
                "NeuroRoute Q3 Financial Summary. Total annual revenue reached $14.2 million in FY2026. "
                "Operating expenses were $9.1 million. Cloud inference costs dropped by 42% after adaptive routing."
            ),
        },
        {
            "filename": "hr_policy.txt",
            "content": "Employees receive 20 paid vacation days per calendar year and remote work stipends.",
        },
    ]
    rag = RAGPipelineComponent(
        chunk_size=180,
        chunk_overlap=30,
        prefer_sentence_transformers=False,  # fast deterministic offline test
    )
    res = rag.execute({"query": "What is the revenue mentioned in the financial report?", "attachments": docs})
    assert res.status == "completed"
    chunks = res.metadata["retrieved_chunks"]
    assert len(chunks) >= 1
    assert any("14.2 million" in c["text"] for c in chunks)


def test_rag_pipeline_missing_documents_fails_honestly():
    rag = RAGPipelineComponent(prefer_sentence_transformers=False)
    res = rag.execute({"query": "What is the revenue?", "attachments": []})
    assert res.status == "failed"
    assert res.error_code == "missing_documents"


def test_gemini_provider_with_mocked_client_and_cost_calculation():
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    tracker = CostTracker(pricing_path)

    fake_interaction = SimpleNamespace(
        id="int_123",
        status="completed",
        output_text="Supervised learning trains models on labeled input-output pairs.",
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_output_tokens=20,
            total_tokens=120,
        ),
    )

    class FakeInteractions:
        def create(self, **kwargs):
            return fake_interaction

    fake_client = SimpleNamespace(interactions=FakeInteractions())
    provider = GeminiProvider(api_key="test-key", cost_tracker=tracker, client=fake_client)
    fast = FastLLMComponent(provider=provider, model_name="gemini-3.5-flash-lite")

    res = fast.execute({"query": "What is supervised learning?"})
    assert res.status == "completed"
    assert "labeled" in res.output_text
    assert res.input_tokens == 100
    assert res.output_tokens == 20
    assert res.cost_status == "estimated"
    assert res.estimated_cost is not None and res.estimated_cost > 0


def test_gemini_provider_error_mapping():
    pricing_path = Path(__file__).resolve().parent.parent / "pricing.yaml"
    tracker = CostTracker(pricing_path)

    unconfigured = GeminiProvider(api_key="", cost_tracker=tracker)
    try:
        unconfigured.generate("hi", model_name="gemini-3.5-flash-lite")
        assert False, "Expected MissingCredentialsError"
    except MissingCredentialsError:
        pass

    class TimeoutInteractions:
        def create(self, **kwargs):
            raise RuntimeError("Request timed out")

    timeout_provider = GeminiProvider(
        api_key="k", cost_tracker=tracker, client=SimpleNamespace(interactions=TimeoutInteractions())
    )
    try:
        timeout_provider.generate("hi", model_name="gemini-3.5-flash-lite")
        assert False, "Expected ProviderTimeoutError"
    except ProviderTimeoutError:
        pass

    class RateLimitInteractions:
        def create(self, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED rate limit")

    rl_provider = GeminiProvider(
        api_key="k", cost_tracker=tracker, client=SimpleNamespace(interactions=RateLimitInteractions())
    )
    try:
        rl_provider.generate("hi", model_name="gemini-3.5-flash-lite")
        assert False, "Expected ProviderRateLimitError"
    except ProviderRateLimitError:
        pass


def test_verifier_detects_math_and_rag_grounding():
    verifier = VerifierComponent()
    ok = verifier.execute(
        {
            "query": "What is 15% of 2400?",
            "candidate_answer": "15% of 2400 equals 360.",
            "calculator_metadata": {"numeric_result": 360.0},
        }
    )
    assert ok.metadata["verification_status"] == "passed"

    bad = verifier.execute(
        {
            "query": "What is 15% of 2400?",
            "candidate_answer": "15% of 2400 equals 420.",
            "calculator_metadata": {"numeric_result": 360.0},
        }
    )
    assert bad.metadata["verification_status"] == "failed"
    assert len(chunk_text("a " * 300, chunk_size=120, chunk_overlap=20)) > 1
