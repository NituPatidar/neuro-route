"""Input and attachment validation utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

ALLOWED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf"}
MAX_QUERY_LENGTH = 10000


class ValidationError(ValueError):
    """Raised when user input or attachments fail validation."""


@dataclass
class ValidatedAttachment:
    filename: str
    content_text: str
    size_bytes: int
    mime_type: str


def validate_query_text(query: Any) -> str:
    """Validate and normalize incoming query text."""
    if not isinstance(query, str):
        raise ValidationError("Field 'query' must be a string.")
    cleaned = query.strip()
    if not cleaned:
        raise ValidationError("Query cannot be empty.")
    if len(cleaned) > MAX_QUERY_LENGTH:
        raise ValidationError(f"Query exceeds maximum length of {MAX_QUERY_LENGTH} characters.")
    return cleaned


def validate_inline_attachment(att: Any, max_bytes: int) -> ValidatedAttachment:
    """Validate an inline attachment object from JSON payload."""
    if not isinstance(att, dict):
        raise ValidationError("Each attachment must be an object.")
    filename = str(att.get("filename") or att.get("name") or "document.txt").strip()
    ext = os.path.splitext(filename)[1].lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported attachment extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    content = att.get("content", "")
    if not isinstance(content, str):
        raise ValidationError(f"Attachment '{filename}' content must be text.")
    size_bytes = len(content.encode("utf-8"))
    if size_bytes > max_bytes:
        raise ValidationError(f"Attachment '{filename}' exceeds max size limit ({max_bytes} bytes).")
    return ValidatedAttachment(
        filename=filename,
        content_text=content,
        size_bytes=size_bytes,
        mime_type=str(att.get("mime_type") or "text/plain"),
    )


def extract_text_from_upload(filename: str, raw_bytes: bytes, max_bytes: int) -> ValidatedAttachment:
    """Validate an uploaded file (txt/md/csv/json/pdf) and extract text safely."""
    safe_name = os.path.basename(filename or "").strip()
    if not safe_name:
        raise ValidationError("Uploaded file must have a valid filename.")
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    if len(raw_bytes) > max_bytes:
        raise ValidationError(f"File '{safe_name}' exceeds maximum size of {max_bytes} bytes.")
    if len(raw_bytes) == 0:
        raise ValidationError(f"File '{safe_name}' is empty.")

    if ext == ".pdf":
        try:
            import io
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(p.strip() for p in pages if p.strip())
            if not text:
                raise ValidationError(f"Could not extract readable text from PDF '{safe_name}'.")
            return ValidatedAttachment(
                filename=safe_name,
                content_text=text,
                size_bytes=len(raw_bytes),
                mime_type="application/pdf",
            )
        except ValidationError:
            raise
        except Exception as exc:
            raise ValidationError(f"Failed to parse PDF '{safe_name}': {exc}") from exc

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")

    if not text.strip():
        raise ValidationError(f"File '{safe_name}' contains no readable text.")

    return ValidatedAttachment(
        filename=safe_name,
        content_text=text,
        size_bytes=len(raw_bytes),
        mime_type="text/plain",
    )
