"""
security_guardrails.py
======================
Centralised security policy for the DB Optimizer Agent pipeline.

Layer 1 – Input Sanitisation   : Strip comments, normalise whitespace before any regex check.
Layer 2 – Denylist              : Block every known destructive / privilege-escalating keyword.
Layer 3 – Allowlist             : Only permit a specific set of read-safe DDL verbs.
Layer 4 – Structural Limits     : Hard caps on DDL length, query length, tool call count.
Layer 5 – PII / Data Scrubbing  : Redact literal values from query text before sending to LLM.
Layer 6 – Audit Logging         : Append-only structured log of every agent action.
"""

from __future__ import annotations

import os
import re
import json
import logging
import time
from pathlib import Path
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Audit Logger
# ─────────────────────────────────────────────────────────────────────────────

_AUDIT_LOG_PATH = (
    Path(os.environ.get("DB_OPTIMIZER_LOG_DIR", ""))
    or Path.home() / ".local" / "state" / "db-optimizer"
)


def _get_audit_logger() -> logging.Logger:
    """Returns a dedicated append-only file logger for the security audit trail."""
    audit = logging.getLogger("db_optimizer.audit")
    if not audit.handlers:
        _AUDIT_LOG_PATH.mkdir(parents=True, exist_ok=True)
        log_file = _AUDIT_LOG_PATH / "agent_audit.log"
        audit.setLevel(logging.INFO)
        handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        handler.setFormatter(
            logging.Formatter('{"time": "%(asctime)s", "level": "%(levelname)s", %(message)s}')
        )
        audit.addHandler(handler)
        audit.propagate = False  # Do NOT bubble up to root logger (prevents terminal leaks)
    return audit

audit_logger = _get_audit_logger()


def audit_log(event: str, agent: str, detail: dict) -> None:
    """Writes a structured JSON entry to the append-only audit log."""
    payload = json.dumps({"event": event, "agent": agent, **detail})[1:-1]  # strip outer {}
    audit_logger.info(payload)


# ─────────────────────────────────────────────────────────────────────────────
# Layer 1 – Input Sanitisation
# ─────────────────────────────────────────────────────────────────────────────

def _strip_sql_comments(sql: str) -> str:
    """
    Removes both line comments (-- …) and block comments (/* … */) from SQL.
    This prevents obfuscation tricks like  DR/*comment*/OP  or  DR--\nOP.
    """
    # Remove block comments (non-greedy, dotall)
    sql = re.sub(r'/\*.*?\*/', ' ', sql, flags=re.DOTALL)
    # Remove line comments
    sql = re.sub(r'--[^\n]*', ' ', sql)
    return sql


def _normalise_whitespace(sql: str) -> str:
    """Collapse all whitespace variants to a single space for reliable regex matching."""
    return re.sub(r'\s+', ' ', sql).strip()


def sanitise_for_analysis(sql: str) -> str:
    """Full normalisation pipeline used before any security check."""
    return _normalise_whitespace(_strip_sql_comments(sql))


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2 – Denylist  (what is NEVER allowed, even in a sandbox)
# ─────────────────────────────────────────────────────────────────────────────

# Each pattern is checked against the comment-stripped, whitespace-normalised SQL.
_DENYLIST_PATTERNS: list[tuple[str, str]] = [
    # Data mutation
    (r'\bDROP\b',                      "DROP statement forbidden"),
    (r'\bDELETE\b',                    "DELETE statement forbidden"),
    (r'\bTRUNCATE\b',                  "TRUNCATE statement forbidden"),
    (r'\bUPDATE\b',                    "UPDATE statement forbidden"),
    (r'\bINSERT\b',                    "INSERT statement forbidden"),
    (r'\bMERGE\b',                     "MERGE statement forbidden"),
    # Privilege escalation
    (r'\bGRANT\b',                     "GRANT statement forbidden"),
    (r'\bREVOKE\b',                    "REVOKE statement forbidden"),
    (r'\bCREATE\s+ROLE\b',             "CREATE ROLE forbidden"),
    (r'\bCREATE\s+USER\b',             "CREATE USER forbidden"),
    (r'\bALTER\s+ROLE\b',             "ALTER ROLE forbidden"),
    (r'\bALTER\s+USER\b',             "ALTER USER forbidden"),
    # Filesystem / OS access
    (r'\bCOPY\b',                      "COPY statement forbidden (filesystem access)"),
    (r'pg_read_file',                  "pg_read_file forbidden"),
    (r'pg_write_file',                 "pg_write_file forbidden"),
    (r'lo_import',                     "lo_import forbidden"),
    (r'lo_export',                     "lo_export forbidden"),
    # Execution / extension abuse
    (r'\bEXECUTE\b',                   "EXECUTE statement forbidden"),
    (r'pg_sleep',                      "pg_sleep forbidden (DoS prevention)"),
    (r'dblink',                        "dblink forbidden (network access)"),
    (r'pg_catalog\s*\.\s*pg_read',    "pg_catalog read functions forbidden"),
    # Schema/ownership changes
    # Blanket deny on all ALTER TABLE forms — only specific approved DDL is allowed.
    # This covers ADD COLUMN, SET, ENABLE TRIGGER, DROP, RENAME, etc.
    (r'\bALTER\s+TABLE\b',             "ALTER TABLE forbidden (use CREATE INDEX/STATISTICS instead)"),
    # Extension installation — can introduce OS-level attack surface (dblink, pg_cron, etc.)
    (r'\bCREATE\s+EXTENSION\b',        "CREATE EXTENSION forbidden (installs server-side code)"),
    (r'\bDROP\s+EXTENSION\b',          "DROP EXTENSION forbidden"),
    # Session termination — could DoS other users on production
    (r'pg_cancel_backend',             "pg_cancel_backend forbidden (session disruption)"),
    (r'pg_terminate_backend',          "pg_terminate_backend forbidden (session disruption)"),
    # Locking / bloating operations — VACUUM FULL takes an exclusive lock
    (r'\bVACUUM\s+FULL\b',             "VACUUM FULL forbidden (takes exclusive table lock in production)"),
    (r'\bVACUUM\s+FREEZE\b',           "VACUUM FREEZE forbidden (takes exclusive table lock)"),
    (r'\bREINDEX\b',                   "REINDEX forbidden (use CREATE INDEX CONCURRENTLY instead)"),
    # Information leakage via system functions
    (r'current_setting\s*\(',          "current_setting() forbidden"),
    (r'set_config\s*\(',               "set_config() forbidden"),
]


def check_denylist(sql: str) -> Optional[str]:
    """
    Returns the violation reason string if the SQL hits any denylist rule.
    Returns None if the SQL is clean.
    Operates on comment-stripped, normalised SQL.
    """
    normalised = sanitise_for_analysis(sql).upper()
    for pattern, reason in _DENYLIST_PATTERNS:
        if re.search(pattern, normalised):
            return reason
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Layer 3 – Allowlist  (what DDL verbs are PERMITTED in the sandbox)
# ─────────────────────────────────────────────────────────────────────────────

# Only these DDL verb prefixes (after normalisation) are allowed as proposed fixes.
_ALLOWED_DDL_PREFIXES = (
    "CREATE INDEX",
    "CREATE UNIQUE INDEX",
    "CREATE STATISTICS",
    "ANALYZE",           # Read-only stats refresh, safe
    "SET LOCAL",         # Already used by the sandbox itself
    "COMMENT ON",        # Metadata only, harmless
)


def check_allowlist(sql: str) -> Optional[str]:
    """
    Returns a violation reason if the SQL does NOT start with an allowed DDL verb.
    Returns None if the SQL is in the allowlist.
    Empty strings (no proposed DDL) are always allowed.
    """
    if not sql.strip():
        return None   # blank DDL = baseline-only run, always permitted

    normalised = sanitise_for_analysis(sql).upper()
    for allowed_prefix in _ALLOWED_DDL_PREFIXES:
        if normalised.startswith(allowed_prefix):
            return None

    return (
        f"Proposed DDL does not match any allowed DDL verb. "
        f"Permitted verbs: {', '.join(_ALLOWED_DDL_PREFIXES)}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Layer 4 – Structural Limits
# ─────────────────────────────────────────────────────────────────────────────

MAX_DDL_LENGTH = 2_000          # characters – stops prompt-stuffed mega-DDL
MAX_QUERY_LENGTH = 10_000       # characters – pg_stat_statements queries can be long
MAX_TOOL_CALLS_PER_AGENT = 8    # hard cap per agent invocation to prevent runaway loops
MAX_SCHEMA_TABLES = 10          # max tables that can be introspected per run


class StructuralLimitError(ValueError):
    """Raised when a hard structural limit is breached."""


def enforce_ddl_length(sql: str) -> None:
    if len(sql) > MAX_DDL_LENGTH:
        raise StructuralLimitError(
            f"Proposed DDL exceeds maximum allowed length "
            f"({len(sql)} chars > {MAX_DDL_LENGTH} chars)."
        )


def enforce_query_length(sql: str) -> None:
    if len(sql) > MAX_QUERY_LENGTH:
        raise StructuralLimitError(
            f"Target query exceeds maximum allowed length "
            f"({len(sql)} chars > {MAX_QUERY_LENGTH} chars)."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Layer 5 – PII / Literal Scrubbing before LLM exposure
# ─────────────────────────────────────────────────────────────────────────────

def scrub_pii_from_query(query: str) -> str:
    """
    Replaces concrete literal values in a SQL query with safe placeholders
    BEFORE sending any query text to the LLM. This prevents real PII
    (email addresses, UUIDs, phone numbers, SSNs, IP addresses) embedded
    in the query from leaking into the LLM provider's context.

    This is applied to the *display* / *prompt* version only.
    The original query is kept intact for EXPLAIN execution.
    """
    # Email addresses
    query = re.sub(r"'[^']*@[^']*\.[^']*'", "'<email_redacted>'", query)
    # UUIDs  (xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)
    query = re.sub(
        r"'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'",
        "'<uuid_redacted>'",
        query,
    )
    # Phone-like numbers  (+1-800-555-0100, (800) 555-0100, etc.)
    query = re.sub(r"'[\+\(]?\d[\d\s\-\(\)]{7,15}\d'", "'<phone_redacted>'", query)
    # Long numeric literals that look like SSN / account numbers
    query = re.sub(r"'\d{9,}'", "'<id_redacted>'", query)
    # IPv4 addresses
    query = re.sub(
        r"'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'",
        "'<ip_redacted>'",
        query,
    )
    return query


def mask_connection_uri(uri: str) -> str:
    """
    Returns a safe, redacted version of a connection URI for display/logging.
    postgresql://user:PASSWORD@host:port/db  →  postgresql://user:***@host:port/db
    """
    return re.sub(r'(?<=://)[^:]+:([^@]+)@', r'***:***@', uri)


# ─────────────────────────────────────────────────────────────────────────────
# Composite Gate – single function called by transaction_manager
# ─────────────────────────────────────────────────────────────────────────────

class SecurityViolationError(Exception):
    """Raised when any security layer rejects a proposed DDL."""


def validate_proposed_ddl(proposed_ddl: str, agent_name: str = "unknown") -> None:
    """
    Run all security layers against a proposed DDL string.
    Raises SecurityViolationError on any violation and writes to the audit log.
    Call this BEFORE executing anything against the database.
    """
    # L4 – Length
    try:
        enforce_ddl_length(proposed_ddl)
    except StructuralLimitError as e:
        audit_log("SECURITY_VIOLATION", agent_name, {"layer": "L4_length", "detail": str(e)})
        raise SecurityViolationError(str(e)) from e

    # L2 – Denylist
    reason = check_denylist(proposed_ddl)
    if reason:
        audit_log("SECURITY_VIOLATION", agent_name, {"layer": "L2_denylist", "detail": reason, "ddl_preview": proposed_ddl[:120]})
        raise SecurityViolationError(f"Denylist violation: {reason}")

    # L3 – Allowlist
    reason = check_allowlist(proposed_ddl)
    if reason:
        audit_log("SECURITY_VIOLATION", agent_name, {"layer": "L3_allowlist", "detail": reason, "ddl_preview": proposed_ddl[:120]})
        raise SecurityViolationError(f"Allowlist violation: {reason}")

    # All checks passed – log the approved DDL
    audit_log("DDL_APPROVED", agent_name, {"ddl_preview": proposed_ddl[:200]})
