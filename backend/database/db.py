"""SQLite connection management and schema initialization for NeuroRoute."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    query_type TEXT,
    complexity_score REAL,
    routing_explanation TEXT,
    attachments_json TEXT,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS executions (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    component_name TEXT NOT NULL,
    execution_order INTEGER NOT NULL,
    provider TEXT,
    model_name TEXT,
    latency_ms REAL NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    estimated_cost REAL,
    cost_status TEXT,
    status TEXT NOT NULL,
    error_message TEXT,
    metadata_json TEXT,
    FOREIGN KEY (request_id) REFERENCES requests(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS responses (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    final_answer TEXT,
    confidence_score REAL,
    confidence_method TEXT,
    confidence_explanation TEXT,
    verification_status TEXT,
    escalation_count INTEGER DEFAULT 0,
    retry_count INTEGER DEFAULT 0,
    total_latency_ms REAL,
    total_cost REAL,
    route_json TEXT,
    details_json TEXT,
    FOREIGN KEY (request_id) REFERENCES requests(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS benchmark_results (
    id TEXT PRIMARY KEY,
    benchmark_id TEXT NOT NULL,
    system_type TEXT NOT NULL,
    query_id TEXT NOT NULL,
    category TEXT,
    query_text TEXT,
    expected_answer TEXT,
    actual_answer TEXT,
    correctness_result REAL,
    evaluation_method TEXT,
    latency_ms REAL,
    cost REAL,
    execution_path TEXT,
    escalation_count INTEGER DEFAULT 0,
    verification_status TEXT,
    status TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_requests_created_at ON requests(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_executions_request_id ON executions(request_id);
CREATE INDEX IF NOT EXISTS idx_responses_request_id ON responses(request_id);
CREATE INDEX IF NOT EXISTS idx_benchmark_id ON benchmark_results(benchmark_id);
"""


class DatabaseManager:
    """Manages SQLite database connections and schema migrations."""

    def __init__(self, sqlite_path: str) -> None:
        self.sqlite_path = sqlite_path
        if sqlite_path != ":memory:":
            Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn: sqlite3.Connection | None = None
        if sqlite_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row

    def initialize(self) -> None:
        """Initialize database schema idempotently."""
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(responses)")}
            if "details_json" not in columns:
                conn.execute("ALTER TABLE responses ADD COLUMN details_json TEXT")

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with foreign keys enabled and automatic commit/rollback."""
        if self._memory_conn is not None:
            conn = self._memory_conn
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return

        conn = sqlite3.connect(self.sqlite_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def health_check(self) -> tuple[bool, str | None]:
        """Verify the database is reachable and core tables exist."""
        try:
            with self.connection() as conn:
                conn.execute("SELECT 1;").fetchone()
                tables = {
                    row["name"]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table';"
                    ).fetchall()
                }
                required = {"requests", "executions", "responses", "benchmark_results"}
                missing = required - tables
                if missing:
                    return False, f"Missing tables: {', '.join(sorted(missing))}"
            return True, None
        except sqlite3.Error as exc:
            return False, str(exc)
