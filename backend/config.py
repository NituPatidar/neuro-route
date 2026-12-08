"""Centralized configuration loader for NeuroRoute."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value)


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value)


def resolve_sqlite_path(database_url: str) -> str:
    """Resolve a SQLite DATABASE_URL into an absolute filesystem path or :memory:."""
    if database_url == "sqlite:///:memory:":
        return ":memory:"
    if database_url.startswith("sqlite:///"):
        rel = database_url[len("sqlite:///"):]
        path = Path(rel)
        if not path.is_absolute():
            path = BASE_DIR / path
        return str(path)
    return database_url


@dataclass
class Config:
    """Application configuration sourced from environment variables."""

    flask_env: str = field(default_factory=lambda: os.getenv("FLASK_ENV", "development"))
    secret_key: str = field(default_factory=lambda: os.getenv("SECRET_KEY", "dev-insecure-change-me"))
    port: int = field(default_factory=lambda: _parse_int(os.getenv("PORT"), 5000))
    debug: bool = field(default_factory=lambda: _parse_bool(os.getenv("FLASK_DEBUG"), False))

    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///neuroroute.db"))
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini"))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_fast_model: str = field(default_factory=lambda: os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite"))
    gemini_advanced_model: str = field(default_factory=lambda: os.getenv("GEMINI_ADVANCED_MODEL", "gemini-4-hydrogen"))

    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    rag_top_k: int = field(default_factory=lambda: _parse_int(os.getenv("RAG_TOP_K"), 4))
    rag_chunk_size: int = field(default_factory=lambda: _parse_int(os.getenv("RAG_CHUNK_SIZE"), 500))
    rag_chunk_overlap: int = field(default_factory=lambda: _parse_int(os.getenv("RAG_CHUNK_OVERLAP"), 80))

    model_failure_threshold: int = field(default_factory=lambda: _parse_int(os.getenv("MODEL_FAILURE_THRESHOLD"), 2))
    model_cooldown_seconds: float = field(default_factory=lambda: _parse_float(os.getenv("MODEL_COOLDOWN_SECONDS"), 30.0))
    model_rate_limit_cooldown_seconds: float = field(
        default_factory=lambda: _parse_float(os.getenv("MODEL_RATE_LIMIT_COOLDOWN_SECONDS"), 60.0)
    )
    retry_backoff_base_seconds: float = field(default_factory=lambda: _parse_float(os.getenv("RETRY_BACKOFF_BASE_SECONDS"), 0.25))
    retry_backoff_max_seconds: float = field(default_factory=lambda: _parse_float(os.getenv("RETRY_BACKOFF_MAX_SECONDS"), 1.0))

    max_retries: int = field(default_factory=lambda: _parse_int(os.getenv("MAX_RETRIES"), 1))
    max_escalations: int = field(default_factory=lambda: _parse_int(os.getenv("MAX_ESCALATIONS"), 2))
    max_execution_time_seconds: int = field(
        default_factory=lambda: _parse_int(os.getenv("MAX_EXECUTION_TIME_SECONDS"), 30)
    )
    complex_primary_timeout_seconds: float = field(
        default_factory=lambda: _parse_float(os.getenv("COMPLEX_PRIMARY_TIMEOUT_SECONDS"), 18.0)
    )
    complex_fallback_reserve_seconds: float = field(
        default_factory=lambda: _parse_float(os.getenv("COMPLEX_FALLBACK_RESERVE_SECONDS"), 7.0)
    )
    complex_verification_reserve_seconds: float = field(
        default_factory=lambda: _parse_float(os.getenv("COMPLEX_VERIFICATION_RESERVE_SECONDS"), 5.0)
    )
    min_provider_timeout_seconds: float = field(
        default_factory=lambda: _parse_float(os.getenv("MIN_PROVIDER_TIMEOUT_SECONDS"), 0.5)
    )
    verifier_timeout_seconds: float = field(
        default_factory=lambda: _parse_float(os.getenv("VERIFIER_TIMEOUT_SECONDS"), 20.0)
    )
    confidence_threshold: float = field(default_factory=lambda: _parse_float(os.getenv("CONFIDENCE_THRESHOLD"), 0.65))
    complexity_high_threshold: float = field(
        default_factory=lambda: _parse_float(os.getenv("COMPLEXITY_HIGH_THRESHOLD"), 0.65)
    )
    max_upload_size_mb: int = field(default_factory=lambda: _parse_int(os.getenv("MAX_UPLOAD_SIZE_MB"), 5))

    benchmark_api_token: str = field(default_factory=lambda: os.getenv("BENCHMARK_API_TOKEN", ""))
    routing_classifier_mode: str = field(default_factory=lambda: os.getenv("ROUTING_CLASSIFIER_MODE", "rules"))
    routing_model_path: Path = field(default_factory=lambda: Path(os.getenv(
        "ROUTING_MODEL_PATH", str(BASE_DIR / "models" / "routing_model.json")
    )))
    routing_policy_path: Path = field(
        default_factory=lambda: Path(os.getenv("ROUTING_POLICY_PATH", str(BASE_DIR / "backend" / "routing_policy.yaml")))
    )
    pricing_config_path: Path = field(
        default_factory=lambda: Path(os.getenv("PRICING_CONFIG_PATH", str(BASE_DIR / "backend" / "pricing.yaml")))
    )

    @property
    def sqlite_path(self) -> str:
        return resolve_sqlite_path(self.database_url)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024
