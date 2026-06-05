"""
history.py
==========
Lightweight SQLite-backed run history store for the DB Optimizer Agent.

Stores a record for every completed pipeline run so users can track:
  • Which queries were optimized (and when)
  • What DDL was applied (or proposed in dry-run mode)
  • Performance gains over time
  • Which migrations are outstanding vs. applied

Database location: ~/.local/state/db-optimizer/history.db
This path can be overridden via the DB_OPTIMIZER_LOG_DIR environment variable.

Security
────────
• Only metadata is stored — no query literal values, no credentials.
• The query_fingerprint is a SHA-256 hash of the scrubbed query (no PII).
• The query_preview is already PII-scrubbed before being passed to record_run().
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.models import RunRecord

_HISTORY_DIR = (
    Path(os.environ.get("DB_OPTIMIZER_LOG_DIR", ""))
    or Path.home() / ".local" / "state" / "db-optimizer"
)
_HISTORY_DB = _HISTORY_DIR / "history.db"

# ── DDL ───────────────────────────────────────────────────────────────────────
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS run_history (
    run_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp            TEXT    NOT NULL,
    query_fingerprint    TEXT    NOT NULL,
    query_preview        TEXT    NOT NULL,
    status               TEXT    NOT NULL,
    winning_ddl          TEXT,
    baseline_ms          REAL,
    optimized_ms         REAL,
    performance_gain_pct REAL,
    migration_up_path    TEXT,
    migration_down_path  TEXT,
    applied              INTEGER NOT NULL DEFAULT 0,
    llm_provider         TEXT,
    llm_model            TEXT
);
"""

_CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_run_history_fingerprint ON run_history (query_fingerprint);
CREATE INDEX IF NOT EXISTS idx_run_history_timestamp   ON run_history (timestamp);
"""


def _get_connection() -> sqlite3.Connection:
    """Opens (and creates if necessary) the SQLite history database."""
    _HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_HISTORY_DB))
    conn.row_factory = sqlite3.Row
    return conn


def init_history_db() -> None:
    """Idempotently creates the history table and indexes."""
    with _get_connection() as conn:
        conn.executescript(_CREATE_TABLE_SQL + _CREATE_INDEX_SQL)


def fingerprint_query(scrubbed_query: str) -> str:
    """Returns a SHA-256 hex digest of the scrubbed query for stable deduplication."""
    return hashlib.sha256(scrubbed_query.strip().encode("utf-8")).hexdigest()


def record_run(record: RunRecord) -> int:
    """
    Inserts a RunRecord into the history database.
    Returns the auto-assigned run_id.
    """
    init_history_db()
    with _get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO run_history (
                timestamp, query_fingerprint, query_preview, status,
                winning_ddl, baseline_ms, optimized_ms, performance_gain_pct,
                migration_up_path, migration_down_path, applied,
                llm_provider, llm_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.timestamp.isoformat(),
                record.query_fingerprint,
                record.query_preview,
                record.status,
                record.winning_ddl,
                record.baseline_ms,
                record.optimized_ms,
                record.performance_gain_pct,
                record.migration_up_path,
                record.migration_down_path,
                1 if record.applied else 0,
                record.llm_provider,
                record.llm_model,
            ),
        )
        return cursor.lastrowid


def get_recent_runs(n: int = 20) -> list[RunRecord]:
    """
    Returns the `n` most recent run records, newest first.
    Returns an empty list if the history database does not yet exist.
    """
    if not _HISTORY_DB.exists():
        return []

    init_history_db()
    with _get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM run_history ORDER BY run_id DESC LIMIT ?", (n,)
        ).fetchall()

    results = []
    for row in rows:
        results.append(
            RunRecord(
                run_id=row["run_id"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
                query_fingerprint=row["query_fingerprint"],
                query_preview=row["query_preview"],
                status=row["status"],
                winning_ddl=row["winning_ddl"],
                baseline_ms=row["baseline_ms"],
                optimized_ms=row["optimized_ms"],
                performance_gain_pct=row["performance_gain_pct"],
                migration_up_path=row["migration_up_path"],
                migration_down_path=row["migration_down_path"],
                applied=bool(row["applied"]),
                llm_provider=row["llm_provider"],
                llm_model=row["llm_model"],
            )
        )
    return results


def get_history_db_path() -> Path:
    """Returns the current history database file path."""
    return _HISTORY_DB
