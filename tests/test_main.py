"""
tests/test_main.py
==================
Unit tests for pure utility functions in main.py:
  - _extract_json_from_llm_output  (Bug #2 fix)
  - _generate_rollback_script
  - _inject_if_not_exists          (Gap #12 fix)
"""

import pytest
from src.main import (
    _extract_json_from_llm_output,
    _generate_rollback_script,
    _inject_if_not_exists,
)


# ─────────────────────────────────────────────────────────────────────────────
# _extract_json_from_llm_output
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractJsonFromLlmOutput:
    def test_plain_json(self):
        text = '{"winning_ddl": "CREATE INDEX idx ON t(c);", "performance_gain_percent": 42.5}'
        result = _extract_json_from_llm_output(text)
        assert result["winning_ddl"] == "CREATE INDEX idx ON t(c);"
        assert result["performance_gain_percent"] == 42.5

    def test_json_with_markdown_fence(self):
        text = '```json\n{"key": "value"}\n```'
        result = _extract_json_from_llm_output(text)
        assert result["key"] == "value"

    def test_json_with_plain_fence(self):
        text = '```\n{"key": "value"}\n```'
        result = _extract_json_from_llm_output(text)
        assert result["key"] == "value"

    def test_json_with_leading_prose(self):
        text = 'Here is my result:\n{"key": "value", "num": 3}'
        result = _extract_json_from_llm_output(text)
        assert result["key"] == "value"
        assert result["num"] == 3

    def test_nested_json_object(self):
        """Nested objects must be fully extracted (not truncated at first closing brace)."""
        text = '{"outer": {"inner": "value"}, "top": 1}'
        result = _extract_json_from_llm_output(text)
        assert result["outer"]["inner"] == "value"
        assert result["top"] == 1

    def test_json_with_trailing_text(self):
        """Trailing text after the JSON should be ignored gracefully."""
        text = '{"key": "value"}\n\nSome additional text the LLM added.'
        result = _extract_json_from_llm_output(text)
        assert result["key"] == "value"

    def test_null_winning_ddl(self):
        text = '{"winning_ddl": null, "performance_gain_percent": 0.0}'
        result = _extract_json_from_llm_output(text)
        assert result["winning_ddl"] is None

    def test_empty_string_returns_empty_dict(self):
        assert _extract_json_from_llm_output("") == {}

    def test_invalid_json_raises(self):
        with pytest.raises(Exception):
            _extract_json_from_llm_output("this is not json at all")


# ─────────────────────────────────────────────────────────────────────────────
# _generate_rollback_script
# ─────────────────────────────────────────────────────────────────────────────

class TestGenerateRollbackScript:
    def test_create_index_rollback(self):
        ddl = "CREATE INDEX idx_orders_user_id ON orders (user_id)"
        rb = _generate_rollback_script(ddl)
        assert "DROP INDEX CONCURRENTLY IF EXISTS idx_orders_user_id" in rb

    def test_create_unique_index_rollback(self):
        ddl = "CREATE UNIQUE INDEX idx_users_email ON users (email)"
        rb = _generate_rollback_script(ddl)
        assert "DROP INDEX CONCURRENTLY IF EXISTS idx_users_email" in rb

    def test_create_index_concurrently_rollback(self):
        ddl = "CREATE INDEX CONCURRENTLY idx_orders_status ON orders (status)"
        rb = _generate_rollback_script(ddl)
        assert "DROP INDEX CONCURRENTLY IF EXISTS idx_orders_status" in rb

    def test_create_statistics_rollback(self):
        ddl = "CREATE STATISTICS stat_orders_user_status ON user_id, status FROM orders"
        rb = _generate_rollback_script(ddl)
        assert "DROP STATISTICS IF EXISTS stat_orders_user_status" in rb

    def test_create_index_if_not_exists_rollback(self):
        ddl = "CREATE INDEX IF NOT EXISTS idx_orders_user_id ON orders (user_id)"
        rb = _generate_rollback_script(ddl)
        assert "DROP INDEX CONCURRENTLY IF EXISTS idx_orders_user_id" in rb

    def test_unknown_ddl_manual_rollback(self):
        ddl = "ANALYZE orders"
        rb = _generate_rollback_script(ddl)
        assert "Manual rollback required" in rb


# ─────────────────────────────────────────────────────────────────────────────
# _inject_if_not_exists
# ─────────────────────────────────────────────────────────────────────────────

class TestInjectIfNotExists:
    def test_basic_create_index(self):
        ddl = "CREATE INDEX idx_foo ON bar (col)"
        result = _inject_if_not_exists(ddl)
        assert "IF NOT EXISTS" in result
        assert "idx_foo" in result

    def test_create_unique_index(self):
        ddl = "CREATE UNIQUE INDEX idx_foo ON bar (col)"
        result = _inject_if_not_exists(ddl)
        assert "IF NOT EXISTS" in result

    def test_create_index_concurrently(self):
        ddl = "CREATE INDEX CONCURRENTLY idx_foo ON bar (col)"
        result = _inject_if_not_exists(ddl)
        assert "IF NOT EXISTS" in result

    def test_already_has_if_not_exists_not_doubled(self):
        ddl = "CREATE INDEX IF NOT EXISTS idx_foo ON bar (col)"
        result = _inject_if_not_exists(ddl)
        # Must not insert a second IF NOT EXISTS
        assert result.count("IF NOT EXISTS") == 1

    def test_create_statistics(self):
        ddl = "CREATE STATISTICS stat_foo ON col1, col2 FROM bar"
        result = _inject_if_not_exists(ddl)
        assert "IF NOT EXISTS" in result
        assert "stat_foo" in result

    def test_analyze_unchanged(self):
        """ANALYZE has no IF NOT EXISTS — should pass through unchanged."""
        ddl = "ANALYZE orders"
        result = _inject_if_not_exists(ddl)
        assert result == ddl
