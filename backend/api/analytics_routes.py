"""Analytics and benchmark API routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

analytics_bp = Blueprint("analytics", __name__, url_prefix="/api")


@analytics_bp.get("/analytics")
def get_analytics():
    """Return aggregate request, latency, cost, and model usage metrics."""
    service = current_app.extensions["neuroroute_analytics"]
    return jsonify(service.get_analytics())


@analytics_bp.post("/benchmark/run")
def run_benchmark():
    """Execute bounded baseline vs adaptive benchmark evaluation."""
    cfg = current_app.extensions["neuroroute_config"]
    bench_service = current_app.extensions["neuroroute_benchmark"]

    if cfg.benchmark_api_token:
        auth_header = request.headers.get("Authorization", "")
        token = request.headers.get("X-Benchmark-Token", "")
        expected = f"Bearer {cfg.benchmark_api_token}"
        if auth_header != expected and token != cfg.benchmark_api_token:
            return jsonify({"error": "Unauthorized benchmark execution request."}), 401

    if cfg.gemini_api_key.strip() and current_app.extensions["neuroroute_benchmark_uses_default_provider"]:
        return jsonify({"error": "Live benchmarking is disabled. Use the offline benchmark CLI."}), 403

    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Benchmark request must be a JSON object."}), 400
    try:
        limit = int(payload.get("limit", 10))
    except (TypeError, ValueError):
        return jsonify({"error": "Field 'limit' must be an integer."}), 400

    if limit < 1 or limit > 30:
        return jsonify({"error": "API benchmark 'limit' must be between 1 and 30 queries (use CLI script for larger runs)."}), 400

    # Ensure at least calculator or configured LLM is usable, otherwise report clearly if user runs full LLM bench without key
    allow_without_llm = bool(payload.get("allow_without_llm", False))
    registry = current_app.extensions["neuroroute_components"]
    fast = registry.get("fast_llm")
    simulated = fast is not None and fast.capabilities().provider == "offline_mock"
    if not cfg.gemini_api_key.strip() and not allow_without_llm and not simulated:
        return (
            jsonify(
                {
                    "error": (
                        "GEMINI_API_KEY is not configured. Use the offline demo server or enable the tool-only comparison."
                    )
                }
            ),
            400,
        )

    try:
        result = bench_service.run_benchmark(limit=limit, persist_traces=False)
        return jsonify(result), 200
    except FileNotFoundError:
        return jsonify({"error": "Benchmark dataset was not found."}), 404
    except Exception:
        current_app.logger.warning("Benchmark execution failed.")
        return jsonify({"error": "Benchmark execution failed."}), 500


@analytics_bp.get("/benchmark/results")
def get_benchmark_results():
    """Return baseline and adaptive comparison metrics for a benchmark run."""
    repo = current_app.extensions["neuroroute_repo"]
    benchmark_id = request.args.get("benchmark_id")
    data = repo.get_benchmark_results(benchmark_id=benchmark_id)
    return jsonify(data)
