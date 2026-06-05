"""
tests/test_security_guardrails.py
==================================
Unit tests for the 6-layer security policy in security_guardrails.py.

These are safety-critical tests — the denylist and allowlist are the primary
defence against destructive DDL reaching the database. Any regression here
is a security issue.
"""

import pytest
from src.security_guardrails import (
    check_denylist,
    check_allowlist,
    sanitise_for_analysis,
    scrub_pii_from_query,
    enforce_ddl_length,
    enforce_query_length,
    validate_proposed_ddl,
    StructuralLimitError,
    SecurityViolationError,
    MAX_DDL_LENGTH,
    MAX_QUERY_LENGTH,
)


# ─────────────────────────────────────────────────────────────────────────────
# Layer 1 — Input Sanitisation
# ─────────────────────────────────────────────────────────────────────────────

class TestSanitiseForAnalysis:
    def test_strips_block_comments(self):
        assert sanitise_for_analysis("DR/*comment*/OP TABLE foo") == "DR OP TABLE foo"

    def test_strips_line_comments(self):
        assert sanitise_for_analysis("DROP -- inline comment\nTABLE foo") == "DROP TABLE foo"

    def test_collapses_whitespace(self):
        assert sanitise_for_analysis("  DROP   TABLE   foo  ") == "DROP TABLE foo"

    def test_empty_string(self):
        assert sanitise_for_analysis("") == ""


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2 — Denylist
# ─────────────────────────────────────────────────────────────────────────────

class TestDenylist:
    # Destructive statements
    @pytest.mark.parametrize("sql", [
        "DROP TABLE users",
        "drop table users",                         # case-insensitive
        "DELETE FROM users WHERE 1=1",
        "TRUNCATE TABLE orders",
        "UPDATE users SET role = 'admin'",
        "INSERT INTO users VALUES (1, 'evil')",
        "MERGE INTO users USING src ON ...",
    ])
    def test_data_mutation_blocked(self, sql):
        assert check_denylist(sql) is not None, f"Expected denylist hit for: {sql}"

    # Privilege escalation
    @pytest.mark.parametrize("sql", [
        "GRANT ALL ON users TO hacker",
        "REVOKE ALL ON users FROM public",
        "CREATE ROLE superadmin",
        "ALTER ROLE admin PASSWORD 'password'",
        "CREATE USER hacker WITH SUPERUSER",
    ])
    def test_privilege_escalation_blocked(self, sql):
        assert check_denylist(sql) is not None

    # Filesystem / OS access
    @pytest.mark.parametrize("sql", [
        "COPY users TO '/etc/passwd'",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_write_file('/tmp/out', 'data')",
        "SELECT lo_import('/etc/passwd')",
        "SELECT lo_export(12345, '/tmp/out')",
    ])
    def test_filesystem_access_blocked(self, sql):
        assert check_denylist(sql) is not None

    # Session disruption
    @pytest.mark.parametrize("sql", [
        "SELECT pg_terminate_backend(12345)",
        "SELECT pg_cancel_backend(12345)",
    ])
    def test_session_disruption_blocked(self, sql):
        assert check_denylist(sql) is not None

    # Locking operations
    @pytest.mark.parametrize("sql", [
        "VACUUM FULL users",
        "VACUUM FREEZE users",
        "REINDEX TABLE users",
    ])
    def test_locking_operations_blocked(self, sql):
        assert check_denylist(sql) is not None

    # System function leakage
    @pytest.mark.parametrize("sql", [
        "SELECT current_setting('session.user')",
        "SELECT set_config('session.user', 'admin', false)",
    ])
    def test_system_functions_blocked(self, sql):
        assert check_denylist(sql) is not None

    # Safe DDL — must NOT be blocked
    @pytest.mark.parametrize("sql", [
        "CREATE INDEX idx_foo ON bar (col)",
        "CREATE UNIQUE INDEX idx_foo ON bar (col)",
        "CREATE STATISTICS stat_foo ON col1, col2 FROM bar",
        "ANALYZE bar",
        "",  # Empty is always safe
    ])
    def test_safe_ddl_passes(self, sql):
        assert check_denylist(sql) is None, f"Expected no denylist hit for: {sql}"


# ─────────────────────────────────────────────────────────────────────────────
# Layer 3 — Allowlist
# ─────────────────────────────────────────────────────────────────────────────

class TestAllowlist:
    @pytest.mark.parametrize("sql", [
        "CREATE INDEX idx_foo ON bar (col)",
        "CREATE UNIQUE INDEX idx_foo ON bar (col)",
        "CREATE INDEX CONCURRENTLY idx_foo ON bar (col)",
        "CREATE UNIQUE INDEX CONCURRENTLY idx_foo ON bar (col)",
        "CREATE INDEX IF NOT EXISTS idx_foo ON bar (col)",
        "CREATE STATISTICS stat_foo ON col1, col2 FROM bar",
        "ANALYZE bar",
        "analyze bar",   # case-insensitive
        "",              # blank = baseline-only run, always permitted
    ])
    def test_allowed_ddl_passes(self, sql):
        assert check_allowlist(sql) is None, f"Expected allowlist pass for: {sql}"

    @pytest.mark.parametrize("sql", [
        "SELECT * FROM users",
        "ALTER TABLE users ADD COLUMN foo INT",
        "DROP TABLE users",
        "EXPLAIN SELECT * FROM users",
        "BEGIN; SELECT 1; COMMIT;",
    ])
    def test_non_ddl_blocked(self, sql):
        assert check_allowlist(sql) is not None, f"Expected allowlist block for: {sql}"


# ─────────────────────────────────────────────────────────────────────────────
# Layer 4 — Structural Limits
# ─────────────────────────────────────────────────────────────────────────────

class TestStructuralLimits:
    def test_ddl_length_ok(self):
        sql = "CREATE INDEX idx_foo ON bar (col);"
        enforce_ddl_length(sql)  # Should not raise

    def test_ddl_length_exceeded(self):
        sql = "CREATE INDEX idx_foo ON bar (col);" + "x" * MAX_DDL_LENGTH
        with pytest.raises(StructuralLimitError):
            enforce_ddl_length(sql)

    def test_query_length_ok(self):
        sql = "SELECT * FROM users WHERE id = $1"
        enforce_query_length(sql)  # Should not raise

    def test_query_length_exceeded(self):
        sql = "SELECT " + "col, " * 3000 + "1 FROM users"
        with pytest.raises(StructuralLimitError):
            enforce_query_length(sql)


# ─────────────────────────────────────────────────────────────────────────────
# Layer 5 — PII Scrubbing
# ─────────────────────────────────────────────────────────────────────────────

class TestScrubPii:
    def test_email_redacted(self):
        q = "SELECT * FROM users WHERE email = 'alice@example.com'"
        assert "alice@example.com" not in scrub_pii_from_query(q)
        assert "<email_redacted>" in scrub_pii_from_query(q)

    def test_uuid_redacted(self):
        q = "SELECT * FROM sessions WHERE id = '550e8400-e29b-41d4-a716-446655440000'"
        assert "550e8400" not in scrub_pii_from_query(q)
        assert "<uuid_redacted>" in scrub_pii_from_query(q)

    def test_ip_redacted(self):
        q = "SELECT * FROM logs WHERE ip = '192.168.1.1'"
        assert "192.168.1.1" not in scrub_pii_from_query(q)
        assert "<ip_redacted>" in scrub_pii_from_query(q)

    def test_long_numeric_id_redacted(self):
        q = "SELECT * FROM payments WHERE ssn = '123456789'"
        result = scrub_pii_from_query(q)
        assert "123456789" not in result

    def test_generic_string_redacted(self):
        """Free-text strings like names must be scrubbed."""
        q = "SELECT * FROM users WHERE name = 'John Smith'"
        result = scrub_pii_from_query(q)
        assert "John Smith" not in result
        assert "<string_redacted>" in result

    def test_short_string_preserved(self):
        """Very short strings (≤ 3 chars) are unlikely PII and kept as-is."""
        q = "SELECT * FROM users WHERE country = 'US'"
        result = scrub_pii_from_query(q)
        # 'US' is 2 chars — should not be scrubbed
        assert "US" in result

    def test_parameterised_query_unchanged(self):
        """Parameterised queries ($1, $2) have no literals to scrub."""
        q = "SELECT * FROM orders WHERE user_id = $1 AND status = $2"
        assert scrub_pii_from_query(q) == q


# ─────────────────────────────────────────────────────────────────────────────
# Composite Gate — validate_proposed_ddl
# ─────────────────────────────────────────────────────────────────────────────

class TestValidateProposedDdl:
    def test_valid_create_index_passes(self):
        validate_proposed_ddl(
            "CREATE INDEX CONCURRENTLY idx_orders_user ON orders (user_id)",
            agent_name="test"
        )  # Should not raise

    def test_drop_index_blocked_by_denylist(self):
        with pytest.raises(SecurityViolationError, match="Denylist violation"):
            validate_proposed_ddl("DROP INDEX idx_orders_user", agent_name="test")

    def test_select_blocked_by_allowlist(self):
        with pytest.raises(SecurityViolationError, match="Allowlist violation"):
            validate_proposed_ddl("SELECT * FROM users", agent_name="test")

    def test_oversized_ddl_blocked_by_length(self):
        oversized = "CREATE INDEX idx ON tbl (col); " + "-- " + "x" * MAX_DDL_LENGTH
        with pytest.raises(SecurityViolationError):
            validate_proposed_ddl(oversized, agent_name="test")

    def test_empty_ddl_passes(self):
        validate_proposed_ddl("", agent_name="test")  # Baseline-only run, always safe

    def test_obfuscated_ddl_blocked(self):
        with pytest.raises(SecurityViolationError, match="Denylist violation"):
            validate_proposed_ddl("DR/**/OP TABLE users", agent_name="test")
