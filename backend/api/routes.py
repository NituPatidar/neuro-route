"""Health and core system API routes."""

from __future__ import annotations

from datetime import datetime, timezone
from flask import Blueprint, current_app, jsonify

system_bp = Blueprint("system", __name__, url_prefix="/api")


@system_bp.get("/health")
def health_check():
    """Return service, database, and component availability status."""
    db = current_app.extensions["neuroroute_db"]
    cfg = current_app.extensions["neuroroute_config"]
    db_ok, db_error = db.health_check()

    components_status = {}
    registry = current_app.extensions.get("neuroroute_components")
    if registry is not None:
        components_status = registry.status_summary()
    fast_component = components_status.get("fast_llm", {})
    provider_name = fast_component.get("provider") or cfg.llm_provider

    status_code = 200 if db_ok else 503
    return (
        jsonify(
            {
                "status": "ok" if db_ok else "degraded",
                "service": "neuroroute-backend",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "database": {"connected": db_ok, "error": db_error},
                "provider": {
                    "name": provider_name,
                    "mode": "offline_mock" if provider_name == "offline_mock" else "configured_provider",
                    "availability_checked_live": False,
                    "api_key_configured": bool(cfg.gemini_api_key.strip()),
                    "fast_model": cfg.gemini_fast_model,
                    "advanced_model": cfg.gemini_advanced_model,
                },
                "components": components_status,
            }
        ),
        status_code,
    )
