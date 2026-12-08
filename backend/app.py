"""Flask application factory for NeuroRoute."""

from __future__ import annotations

import logging
from flask import Flask, jsonify
from flask_cors import CORS

from backend.api.analytics_routes import analytics_bp
from backend.api.query_routes import query_bp
from backend.api.routes import system_bp
from backend.components.registry import ComponentRegistry
from backend.config import Config
from backend.core.execution_manager import ExecutionManager
from backend.database.db import DatabaseManager
from backend.database.repositories import RequestRepository
from backend.providers.base import ModelProvider
from backend.providers.provider_factory import create_provider
from backend.services.analytics_service import AnalyticsService
from backend.services.benchmark_service import BenchmarkService
from backend.services.cost_tracker import CostTracker
from backend.utils.logging_config import configure_logging

logger = logging.getLogger(__name__)


def create_app(
    config: Config | None = None,
    provider_override: ModelProvider | None = None,
) -> Flask:
    """Create and configure the NeuroRoute Flask application."""
    cfg = config or Config()
    configure_logging("DEBUG" if cfg.debug else "INFO")

    app = Flask(__name__)
    app.config["SECRET_KEY"] = cfg.secret_key
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_bytes + (1024 * 1024)
    CORS(app, resources={r"/api/*": {"origins": "*"}})

    db = DatabaseManager(cfg.sqlite_path)
    db.initialize()
    repo = RequestRepository(db)

    cost_tracker = CostTracker(cfg.pricing_config_path)
    provider = provider_override or create_provider(cfg, cost_tracker)
    registry = ComponentRegistry.from_config(cfg, provider)
    execution_manager = ExecutionManager(config=cfg, registry=registry, repository=repo)
    complex_budget = sum(execution_manager.budget_policy.profile_for("COMPLEX_REASONING"))
    if complex_budget >= cfg.max_execution_time_seconds:
        logger.warning(
            "Complex budget cap and reserves total %.2fs against a %.2fs request deadline. "
            "Set their sum below the deadline to leave time for request overhead.",
            complex_budget, cfg.max_execution_time_seconds,
        )
    analytics_service = AnalyticsService(repository=repo, cost_tracker=cost_tracker)
    benchmark_service = BenchmarkService(
        config=cfg, execution_manager=execution_manager, repository=repo
    )

    app.extensions["neuroroute_config"] = cfg
    app.extensions["neuroroute_db"] = db
    app.extensions["neuroroute_repo"] = repo
    app.extensions["neuroroute_cost_tracker"] = cost_tracker
    app.extensions["neuroroute_components"] = registry
    app.extensions["neuroroute_execution_manager"] = execution_manager
    app.extensions["neuroroute_analytics"] = analytics_service
    app.extensions["neuroroute_benchmark"] = benchmark_service
    app.extensions["neuroroute_benchmark_uses_default_provider"] = provider_override is None

    app.register_blueprint(system_bp)
    app.register_blueprint(query_bp)
    app.register_blueprint(analytics_bp)

    @app.errorhandler(413)
    def payload_too_large(_err):
        return jsonify({"error": "Uploaded payload exceeds maximum allowed size."}), 413

    @app.errorhandler(404)
    def not_found(_err):
        return jsonify({"error": "Requested endpoint not found."}), 404

    @app.errorhandler(500)
    def internal_error(err):
        logger.exception("Unhandled server error: %s", err)
        return jsonify({"error": "Internal server error."}), 500

    return app


if __name__ == "__main__":
    app = create_app()
    cfg = app.extensions["neuroroute_config"]
    app.run(host="0.0.0.0", port=cfg.port, debug=cfg.debug)
