"""
tests/test_history.py
=====================
Unit tests for the SQLite run history store (history.py).
Uses a temporary database path to avoid polluting the user's real history.
"""

import pytest
import os
import tempfile
import datetime
from pathlib import Path
from unittest.mock import patch


@pytest.fixture(autouse=True)
def isolated_history_db(tmp_path):
    """Redirect all history operations to a temporary directory for test isolation."""
    with patch.dict(os.environ, {"DB_OPTIMIZER_LOG_DIR": str(tmp_path)}):
        # Re-import to pick up the patched environment variable
        import importlib
        import src.history as history_mod
        importlib.reload(history_mod)
        yield history_mod


def _make_run(status="success", gain=42.5, applied=True):
    from src.models import RunRecord
    return RunRecord(
        query_fingerprint="abc123",
        query_preview="SELECT * FROM orders WHERE user_id = $1",
        status=status,
        winning_ddl="CREATE INDEX CONCURRENTLY idx_test ON orders (user_id)",
        baseline_ms=500.0,
        optimized_ms=12.0,
        performance_gain_pct=gain,
        migration_up_path="/tmp/up.sql",
        migration_down_path="/tmp/down.sql",
        applied=applied,
        llm_provider="groq",
        llm_model="llama-3.3-70b-versatile",
    )


class TestHistoryStore:
    def test_record_and_retrieve(self, isolated_history_db):
        hist = isolated_history_db
        run = _make_run()
        run_id = hist.record_run(run)
        assert run_id is not None and run_id > 0

        runs = hist.get_recent_runs(10)
        assert len(runs) == 1
        assert runs[0].status == "success"
        assert runs[0].performance_gain_pct == 42.5
        assert runs[0].applied is True

    def test_multiple_runs_ordered_newest_first(self, isolated_history_db):
        hist = isolated_history_db
        for status in ["error", "no_improvement", "success"]:
            hist.record_run(_make_run(status=status, gain=10.0))

        runs = hist.get_recent_runs(10)
        assert runs[0].status == "success"   # Most recent first

    def test_limit_respected(self, isolated_history_db):
        hist = isolated_history_db
        for _ in range(15):
            hist.record_run(_make_run())

        runs = hist.get_recent_runs(5)
        assert len(runs) == 5

    def test_empty_history_returns_empty_list(self, isolated_history_db):
        hist = isolated_history_db
        runs = hist.get_recent_runs(20)
        assert runs == []

    def test_fingerprint_is_deterministic(self, isolated_history_db):
        hist = isolated_history_db
        q = "SELECT * FROM orders WHERE user_id = $1 AND status = $2"
        fp1 = hist.fingerprint_query(q)
        fp2 = hist.fingerprint_query(q)
        assert fp1 == fp2

    def test_fingerprint_differs_for_different_queries(self, isolated_history_db):
        hist = isolated_history_db
        fp1 = hist.fingerprint_query("SELECT 1")
        fp2 = hist.fingerprint_query("SELECT 2")
        assert fp1 != fp2
