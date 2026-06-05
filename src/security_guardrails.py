"""
security_guardrails.py
======================
Centralised security policy for the DB Optimizer Agent pipeline.

Layer 1 – Input Sanitisation   : Strip comments, normalise whitespace before any regex check.
Layer 2 – Denylist              : Block every known destructive / privilege-escalating keyword.
Layer 3 – Allowlist             : Only permit a specific set of read-safe DDL verbs.
Layer 4 – Structural Limits     : Hard caps on DDL length, query length, tool call count.
Layer 5 – PII / Data Scrubbing  : Redact literal values from query text before sending to LLM.
Layer 6 – Audit Logging         : Append-only rotating structured log of every agent action.
"""

from __future__ import annotations

import os
import re
import json
import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Audit Logger  (L6 — append-only, rotating at 10 MB, 3 backups)
# ─────────────────────────────────────────────────────────────────────────────

_AUDIT_LOG_PATH = (
    Path(os.environ.get("DB_OPTIMIZER_LOG_DIR", ""))
    or Path.home() / ".local" / "state" / "db-optimizer"
)

_AUDIT_LOG_MAX_BYTES = 10 * 1024 * 1024   # 10 MB per file
_AUDIT_LOG_BACKUP_COUNT = 3                # keep 3 rotated files → max 40 MB total


def _get_audit_logger() -> logging.Logger:
    """Returns a dedicated rotating file logger for the security audit trail."""
    audit = logging.getLogger("db_optimizer.audit")
    if not audit.handlers:
        _AUDIT_LOG_PATH.mkdir(parents=True, exist_ok=True)
        log_file = _AUDIT_LOG_PATH / "agent_audit.log"
        audit.setLevel(logging.INFO)
        handler = RotatingFileHandler(
            log_file,
            mode="a",
            maxBytes=_AUDIT_LOG_MAX_BYTES,
            backupCount=_AUDIT_LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter('{"time": "%(asctime)s", "level": "%(levelname)s", %(message)s}')
        )
        audit.addHandler(handler)
        audit.propagate = False  # Do NOT bubble up to root logger (prevents terminal leaks)
    return audit


audit_logger = _get_audit_logger()


def audit_log(event: str, agent: str, detail: dict) -> None:
    """Writes a structured JSON entry to the rotating audit log."""
    payload = json.dumps({"event": event, "agent": agent, **detail})[1:-1]  # strip outer {}
    audit_logger.info(payload)


def get_audit_log_path() -> Path:
    """Returns the current audit log file path (for use by --show-audit)."""
    return _AUDIT_LOG_PATH / "agent_audit.log"


def read_recent_audit_events(n: int = 50) -> list[dict]:
    """
    Reads the last `n` JSON audit log entries and returns them as parsed dicts.
    Gracefully handles malformed lines from mid-write entries.
    """
    log_file = get_audit_log_path()
    if not log_file.exists():
        return []

    events: list[dict] = []
    try:
        with log_file.open("r", encoding="utf-8") as f:
            for raw_line in f:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    # The formatter wraps the payload in a full JSON object line
                    # e.g. {"time": "...", "level": "INFO", "event": "...", ...}
                    events.append(json.loads(raw_line))
                except json.JSONDecodeError:
                    pass  # Skip any partially-written lines
    except OSError:
        pass

    return events[-n:]  # Most recent N events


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
# Obfuscation-split keyword detector
# Catches tricks like DR/**/OP, DR--\nOP, DR\t OP that survive comment
# stripping by removing ALL whitespace/comment characters THEN matching.
# ─────────────────────────────────────────────────────────────────────────────

_OBFUSCATED_KEYWORDS = [
    ("DROP",    "DROP statement forbidden"),
    ("DELETE",  "DELETE statement forbidden"),
    ("INSERT",  "INSERT statement forbidden"),
    ("UPDATE",  "UPDATE statement forbidden"),
    ("GRANT",   "GRANT statement forbidden"),
    ("REVOKE",  "REVOKE statement forbidden"),
    ("EXECUTE", "EXECUTE statement forbidden"),
]


def _check_obfuscated_keywords(raw_sql: str) -> str | None:
    """
    Secondary obfuscation detector — strips ALL non-alpha characters and
    checks for dangerous keywords in the collapsed result.

    Example: 'DR/**/OP' → 'DROP' (detected).
    Only applied to uppercase-collapsed, purely-alpha view of the SQL.
    """
    # Collapse to letters only (removes spaces, comments, punctuation, digits)
    alpha_only = re.sub(r'[^A-Za-z]', '', raw_sql).upper()
    for keyword, reason in _OBFUSCATED_KEYWORDS:
        if keyword in alpha_only:
            return reason
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2 – Denylist  (what is NEVER allowed, even in a sandbox)
# ─────────────────────────────────────────────────────────────────────────────

# Each pattern is checked against the comment-stripped, whitespace-normalised SQL.
# NOTE: The normalised SQL is uppercased before matching, so keyword patterns use \b
# word boundaries. Function-name patterns (lowercase names) are matched with IGNORECASE
# against the ORIGINAL sanitised SQL (mixed case) to handle both cases correctly.
_DENYLIST_PATTERNS: list[tuple[str, str, bool]] = [
    # (pattern, reason, use_case_insensitive)
    # Data mutation — keywords, matched uppercase
    (r'\bDROP\b',                      "DROP statement forbidden",                                   False),
    (r'\bDELETE\b',                    "DELETE statement forbidden",                                 False),
    (r'\bTRUNCATE\b',                  "TRUNCATE statement forbidden",                               False),
    (r'\bUPDATE\b',                    "UPDATE statement forbidden",                                 False),
    (r'\bINSERT\b',                    "INSERT statement forbidden",                                 False),
    (r'\bMERGE\b',                     "MERGE statement forbidden",                                  False),
    # Privilege escalation
    (r'\bGRANT\b',                     "GRANT statement forbidden",                                  False),
    (r'\bREVOKE\b',                    "REVOKE statement forbidden",                                 False),
    (r'\bCREATE\s+ROLE\b',             "CREATE ROLE forbidden",                                      False),
    (r'\bCREATE\s+USER\b',             "CREATE USER forbidden",                                      False),
    (r'\bALTER\s+ROLE\b',              "ALTER ROLE forbidden",                                       False),
    (r'\bALTER\s+USER\b',              "ALTER USER forbidden",                                       False),
    # Filesystem / OS access — function names are lowercase identifiers
    (r'\bCOPY\b',                      "COPY statement forbidden (filesystem access)",                False),
    (r'pg_read_file',                  "pg_read_file forbidden",                                     True),
    (r'pg_write_file',                 "pg_write_file forbidden",                                    True),
    (r'lo_import',                     "lo_import forbidden",                                        True),
    (r'lo_export',                     "lo_export forbidden",                                        True),
    # Execution / extension abuse
    (r'\bEXECUTE\b',                   "EXECUTE statement forbidden",                                False),
    (r'pg_sleep',                      "pg_sleep forbidden (DoS prevention)",                        True),
    (r'dblink',                        "dblink forbidden (network access)",                          True),
    (r'pg_catalog\s*\.\s*pg_read',    "pg_catalog read functions forbidden",                        True),
    # Schema/ownership changes
    (r'\bALTER\s+TABLE\b',             "ALTER TABLE forbidden (use CREATE INDEX/STATISTICS instead)", False),
    # Extension installation
    (r'\bCREATE\s+EXTENSION\b',        "CREATE EXTENSION forbidden (installs server-side code)",     False),
    (r'\bDROP\s+EXTENSION\b',          "DROP EXTENSION forbidden",                                   False),
    # Session termination
    (r'pg_cancel_backend',             "pg_cancel_backend forbidden (session disruption)",           True),
    (r'pg_terminate_backend',          "pg_terminate_backend forbidden (session disruption)",        True),
    # Locking / bloating operations
    (r'\bVACUUM\s+FULL\b',             "VACUUM FULL forbidden (takes exclusive table lock)",          False),
    (r'\bVACUUM\s+FREEZE\b',           "VACUUM FREEZE forbidden (takes exclusive table lock)",        False),
    (r'\bREINDEX\b',                   "REINDEX forbidden (use CREATE INDEX CONCURRENTLY instead)",  False),
    # Information leakage via system functions
    (r'current_setting\s*\(',          "current_setting() forbidden",                                True),
    (r'set_config\s*\(',               "set_config() forbidden",                                     True),
]


def check_denylist(sql: str) -> Optional[str]:
    """
    Returns the violation reason string if the SQL hits any denylist rule.
    Returns None if the SQL is clean.

    Keyword patterns are matched against the uppercased, sanitised SQL.
    Function-name patterns (pg_read_file, lo_import, etc.) are matched
    case-insensitively against the mixed-case sanitised SQL so they catch
    both 'pg_read_file(...)' and 'PG_READ_FILE(...)' forms.
    """
    sanitised = sanitise_for_analysis(sql)
    normalised_upper = sanitised.upper()
    for pattern, reason, case_insensitive in _DENYLIST_PATTERNS:
        target = sanitised if case_insensitive else normalised_upper
        flags = re.IGNORECASE if case_insensitive else 0
        if re.search(pattern, target, flags):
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
    (email addresses, UUIDs, phone numbers, SSNs, IP addresses, and any
    quoted string ≥ 4 chars) embedded in the query from leaking into the
    LLM provider's context.

    Applied to the *display* / *prompt* version only.
    The original query is kept intact for EXPLAIN execution.

    Order matters — more specific patterns must come BEFORE the generic fallback.
    The generic fallback excludes already-redacted placeholders (< and > chars)
    to prevent double-replacement of previously matched values.
    """
    # Email addresses (quoted) — must come first
    query = re.sub(r"'[^']*@[^']*\.[^']*'", "'<email_redacted>'", query)

    # UUIDs  (xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx)
    query = re.sub(
        r"'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'",
        "'<uuid_redacted>'",
        query,
    )

    # IPv4 addresses (before phone to avoid '192.168.1.1' matching phone pattern)
    query = re.sub(
        r"'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'",
        "'<ip_redacted>'",
        query,
    )

    # Phone-like numbers  (+1-800-555-0100, (800) 555-0100, etc.)
    query = re.sub(r"'[\+\(]?\d[\d\s\-\(\)]{7,15}\d'", "'<phone_redacted>'", query)

    # Long numeric literals that look like SSN / account numbers (≥ 9 digits)
    query = re.sub(r"'\d{9,}'", "'<id_redacted>'", query)

    # Generic string literals: any single-quoted string ≥ 4 characters that has
    # NOT already been replaced by a more-specific redaction above.
    # Excludes already-redacted placeholders (which contain '<' and '>').
    # We keep very short literals (e.g. 'US', 'en') as they are rarely PII.
    query = re.sub(r"'(?![^']*<[^']*>)[^']{4,}'", "'<string_redacted>'", query)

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

    # L1.5 – Obfuscation Split Keyword check
    obf_reason = _check_obfuscated_keywords(proposed_ddl)
    if obf_reason:
        audit_log("SECURITY_VIOLATION", agent_name, {"layer": "L1.5_obfuscation", "detail": obf_reason, "ddl_preview": proposed_ddl[:120]})
        raise SecurityViolationError(f"Denylist violation: {obf_reason}")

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
