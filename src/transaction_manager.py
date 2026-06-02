import asyncpg
import json
import re
from typing import Dict, Any
from src.security_guardrails import (
    SecurityViolationError,
    StructuralLimitError,
    validate_proposed_ddl,
    audit_log,
)


class ForceRollbackException(Exception):
    pass


class DestructiveCommandException(SecurityViolationError):
    """Raised when proposed DDL violates any security layer."""
    pass


async def test_hypothesis_in_transaction(
    conn: asyncpg.Connection, 
    proposed_ddl: str, 
    target_query: str,
    agent_name: str = "validation_agent",
) -> Dict[str, Any]:
    """
    Sandbox Executor — always rolls back.

    Security layers applied (in order) before any DB execution:
      L4 – Structural length limit on DDL
      L2 – Denylist check (destructions, privilege escalation, FS access)
      L3 – Allowlist check (only CREATE INDEX / STATISTICS / ANALYZE permitted)
      DB – Statement-level timeout (3 000 ms) injected via SET LOCAL
      DB – asyncpg transaction() guarantees ROLLBACK on any exit path

    Parameters
    ----------
    conn         : Active asyncpg connection (must not be in auto-commit mode)
    proposed_ddl : DDL to test — empty string means baseline-only run
    target_query : The parameterised-replaced EXPLAIN target
    agent_name   : Passed through to the audit log for traceability
    """
    # ── Security Gate ──────────────────────────────────────────────────────
    try:
        validate_proposed_ddl(proposed_ddl, agent_name=agent_name)
    except SecurityViolationError as exc:
        raise DestructiveCommandException(str(exc)) from exc

    plan_json = None

    try:
        # asyncpg transaction() context manager issues BEGIN and guarantees
        # ROLLBACK even if an exception propagates — no commit path exists here.
        async with conn.transaction():

            # ── Fail-Safe DB-Level Timeout ─────────────────────────────────
            # SET LOCAL scopes the timeout to this transaction only.
            await conn.execute("SET LOCAL statement_timeout = 3000;")

            # ── Apply the proposed DDL inside the sandboxed transaction ────
            if proposed_ddl.strip():
                audit_log(
                    "DDL_EXECUTING",
                    agent_name,
                    {"ddl_preview": proposed_ddl[:200], "sandboxed": True},
                )
                await conn.execute(proposed_ddl)

            # ── Run EXPLAIN ANALYZE ────────────────────────────────────────
            # Only EXPLAIN is run — no real data modification reaches the DB.
            explain_query = f"EXPLAIN (ANALYZE, FORMAT JSON) {target_query};"
            result = await conn.fetchval(explain_query)
            plan_json = json.loads(result)

            # ── Force Rollback ─────────────────────────────────────────────
            raise ForceRollbackException("Sandbox completed — rolling back.")

    except ForceRollbackException:
        audit_log("SANDBOX_ROLLED_BACK", agent_name, {"status": "success"})

    except asyncpg.exceptions.QueryCanceledError:
        audit_log("SANDBOX_TIMEOUT", agent_name, {"detail": "statement_timeout exceeded 3000ms"})
        raise

    except DestructiveCommandException:
        raise  # Already logged by validate_proposed_ddl

    except Exception as exc:
        audit_log("SANDBOX_ERROR", agent_name, {"error": str(exc)[:300]})
        raise

    return plan_json
