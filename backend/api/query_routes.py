"""Query execution and request trace inspection endpoints."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from backend.utils.validators import (
    ValidationError,
    extract_text_from_upload,
    validate_inline_attachment,
    validate_query_text,
)

query_bp = Blueprint("query", __name__, url_prefix="/api")


@query_bp.before_request
def protect_history_deletion():
    """Accept destructive browser requests only through the app's own origin."""
    if request.method != "DELETE":
        return None
    site = request.headers.get("Sec-Fetch-Site")
    origin = request.headers.get("Origin")
    if site in {"cross-site", "same-site"} or (
        not site and origin and origin != request.host_url.rstrip("/")
    ):
        return jsonify({"error": "Open NeuroRoute to change saved requests."}), 403
    return None


@query_bp.post("/query")
def submit_query():
    """Accept a user query (JSON or multipart form with file uploads) and run NeuroRoute."""
    cfg = current_app.extensions["neuroroute_config"]
    manager = current_app.extensions["neuroroute_execution_manager"]

    attachments = []
    force_baseline = False

    if request.content_type and "multipart/form-data" in request.content_type:
        raw_query = request.form.get("query", "")
        force_baseline = str(request.form.get("force_baseline", "false")).lower() in {"1", "true", "yes"}
        files = request.files.getlist("files") or request.files.getlist("attachments")
        try:
            query = validate_query_text(raw_query)
            for f in files:
                if not f or not f.filename:
                    continue
                raw_bytes = f.read()
                att = extract_text_from_upload(f.filename, raw_bytes, cfg.max_upload_bytes)
                attachments.append(
                    {
                        "filename": att.filename,
                        "content_text": att.content_text,
                        "size_bytes": att.size_bytes,
                        "mime_type": att.mime_type,
                    }
                )
        except ValidationError as exc:
            return jsonify({"error": str(exc)}), 400
    else:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400
        force_baseline = bool(payload.get("force_baseline", False))
        try:
            query = validate_query_text(payload.get("query"))
            raw_atts = payload.get("attachments") or []
            if not isinstance(raw_atts, list):
                return jsonify({"error": "Field 'attachments' must be a list."}), 400
            for raw_att in raw_atts:
                att = validate_inline_attachment(raw_att, cfg.max_upload_bytes)
                attachments.append(
                    {
                        "filename": att.filename,
                        "content_text": att.content_text,
                        "size_bytes": att.size_bytes,
                        "mime_type": att.mime_type,
                    }
                )
        except ValidationError as exc:
            return jsonify({"error": str(exc)}), 400

    result = manager.execute_query(
        query=query,
        attachments=attachments,
        force_baseline=force_baseline,
        persist=True,
    )
    status_code = 200 if result.get("status") == "completed" else 502
    return jsonify({**result, "attachments": [item["filename"] for item in attachments]}), status_code


@query_bp.get("/requests")
def list_requests():
    """Return paginated history of executed requests."""
    repo = current_app.extensions["neuroroute_repo"]
    try:
        limit = min(200, max(1, int(request.args.get("limit", 50))))
        offset = max(0, int(request.args.get("offset", 0)))
    except ValueError:
        return jsonify({"error": "Query parameters 'limit' and 'offset' must be integers."}), 400

    items = repo.list_requests(limit=limit, offset=offset)
    return jsonify({"requests": items, "count": len(items)})


@query_bp.get("/requests/<request_id>")
def get_request_trace(request_id: str):
    """Return full execution trace for a specific request_id."""
    repo = current_app.extensions["neuroroute_repo"]
    trace = repo.get_request_trace(request_id)
    if trace is None:
        return jsonify({"error": f"Request '{request_id}' not found."}), 404
    return jsonify(trace)


@query_bp.delete("/requests/<request_id>")
def delete_request(request_id: str):
    repo = current_app.extensions["neuroroute_repo"]
    repo.delete_request(request_id)
    return "", 204


@query_bp.delete("/requests/<request_id>/attachments/<int:index>")
def remove_request_attachment(request_id: str, index: int):
    payload = request.get_json(silent=True)
    expected = payload.get("attachments") if isinstance(payload, dict) else None
    if not isinstance(expected, list) or index >= len(expected) or not all(isinstance(name, str) for name in expected):
        return jsonify({"error": "Select an attachment from the saved request."}), 400

    repo = current_app.extensions["neuroroute_repo"]
    outcome, attachments = repo.remove_request_attachment(request_id, index, expected)
    if outcome == "missing":
        return jsonify({"error": "This request is no longer in history."}), 404
    if outcome == "conflict":
        return jsonify({"error": "The saved attachments changed. Select the file again.", "attachments": attachments}), 409
    return jsonify({"attachments": attachments})
