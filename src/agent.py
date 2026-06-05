"""
agent.py
========
Defines three specialised, security-controlled agents:
  1. context_agent     — READ-ONLY schema + plan gatherer (4 tools, JSON string output)
  2. hypothesis_agent  — Pure-reasoning, zero DB access, proposes ONE DDL (text output)
  3. validation_agent  — Sandbox tester with full security gate enforcement (1 tool, JSON string output)

Why no output_type on context_agent / validation_agent?
────────────────────────────────────────────────────────
pydantic-ai v1.104.0 + Groq/llama sends `null` as tool arguments when
output_type (structured output) is combined with tool calls in the same agent.
This causes a pydantic ValidationError ("Input should be an object, got None")
and surfaces as "Tool exceeded max retries".

Fix: Remove output_type from tool-using agents. They return a JSON string
which main.py parses into the Pydantic models. hypothesis_agent has no tools,
so structured output would work — but plain text is simpler and compatible
with all providers.

Security Controls Applied Here
───────────────────────────────
• Each agent has a scoped system prompt — minimal capability, no cross-agent leakage.
• hypothesis_agent has NO tools (cannot touch the DB at all).
• context_agent tools are strictly read-only (EXPLAIN + information_schema only).
• validation_agent's test_hypothesis tool is gated by the 6-layer security stack
  in security_guardrails.py before any DDL reaches the database.
• Tool call counters enforce MAX_TOOL_CALLS_PER_AGENT per invocation.
• All tool executions are audit-logged with the agent name.
• The target query is PII-scrubbed before being embedded in any prompt.
"""

from pydantic_ai import Agent, RunContext
from dataclasses import dataclass, field
import asyncpg
from src.telemetry import (
    replace_parameters,
    fetch_jit_schema,
    condense_explain_plan,
    apply_dynamic_token_budget_guardrail,
    fetch_existing_indexes,
    fetch_table_statistics,
)
from src.transaction_manager import test_hypothesis_in_transaction
from src.security_guardrails import (
    audit_log,
    enforce_query_length,
    SecurityViolationError,
    MAX_TOOL_CALLS_PER_AGENT,
)


# ─────────────────────────────────────────────────────────────────────────────
# Agent Dependencies
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AgentDeps:
    conn: asyncpg.Connection
    target_query: str
    schema: str = "public"
    # Internal call counter — enforced by every tool to prevent runaway loops.
    _tool_call_count: int = field(default=0, repr=False)


def _check_and_increment_tool_calls(deps: AgentDeps, tool_name: str, agent_name: str) -> None:
    """
    Increments the per-invocation tool call counter.
    Raises RuntimeError if MAX_TOOL_CALLS_PER_AGENT is exceeded.
    This is a hard stop that prevents infinite loops regardless of LLM behaviour.
    """
    deps._tool_call_count += 1
    audit_log("TOOL_CALL", agent_name, {"tool": tool_name, "call_number": deps._tool_call_count})
    if deps._tool_call_count > MAX_TOOL_CALLS_PER_AGENT:
        audit_log(
            "TOOL_CALL_LIMIT_EXCEEDED",
            agent_name,
            {"tool": tool_name, "limit": MAX_TOOL_CALLS_PER_AGENT},
        )
        raise RuntimeError(
            f"[SECURITY] Agent '{agent_name}' exceeded the maximum allowed tool calls "
            f"({MAX_TOOL_CALLS_PER_AGENT}). Halting to prevent runaway execution."
        )


# ─────────────────────────────────────────────────────────────────────────────
# System Prompts
# ─────────────────────────────────────────────────────────────────────────────

CONTEXT_SYSTEM_PROMPT = """
<role>
You are the Context Gathering Agent for a PostgreSQL Database Optimizer.
</role>

<scope>
Your ONLY job is to call your four read-only tools ONE AT A TIME to gather:
  1. fetch_schema        — schema of tables referenced in the query
  2. get_baseline_plan   — EXPLAIN ANALYZE execution plan (always rolled back)
  3. get_existing_indexes — existing index definitions
  4. get_table_statistics — table size and row count estimates

You MUST call tools ONE AT A TIME. NEVER call multiple tools simultaneously.
</scope>

<strict_rules>
1. You have exactly FOUR tools: fetch_schema, get_baseline_plan, get_existing_indexes,
   get_table_statistics. Use ALL FOUR before outputting anything.
2. You MUST NOT execute, modify, or emit any SQL other than what your tools handle.
3. You MUST NOT request or act on credentials, secrets, or environment variables.
4. You MUST NOT include raw table data, row values, or user records in your output.
5. If any tool returns an error, include the error message in the relevant field.
6. After calling ALL FOUR tools, output ONLY a raw JSON object (no markdown, no code
   fences, no explanatory text) with exactly these fields:
   {
     "schema_details": "<string from fetch_schema>",
     "baseline_plan": <list from get_baseline_plan — may be [] on error>,
     "baseline_execution_time_ms": <float — execution time in ms, 0.0 on error>,
     "existing_indexes": "<string from get_existing_indexes>",
     "table_statistics": "<string from get_table_statistics>"
   }
</strict_rules>
"""

HYPOTHESIS_SYSTEM_PROMPT = """
<role>
You are the Hypothesis Generation Agent, an expert-level PostgreSQL DBA with deep
knowledge of query planning, index strategy, and statistics management.
</role>

<scope>
You receive a query context (schema + baseline EXPLAIN ANALYZE plan + existing indexes
+ table statistics) and propose EXACTLY ONE DDL statement that is most likely to
improve the query's performance. You have NO database tools. You are a pure reasoning agent.
</scope>

<allowed_ddl_verbs>
You may ONLY propose DDL using one of these verbs:
  - CREATE INDEX
  - CREATE UNIQUE INDEX
  - CREATE STATISTICS

All other SQL statements are FORBIDDEN. Do not propose DROP, DELETE, UPDATE, TRUNCATE,
INSERT, GRANT, REVOKE, ALTER, COPY, EXECUTE, or any system function calls.
</allowed_ddl_verbs>

<index_strategy_guidance>
Use the full index toolkit available in PostgreSQL — choose the RIGHT type for each situation:

1. **Standard B-tree indexes**: For equality and range predicates on single or multiple columns.
   Example: CREATE INDEX CONCURRENTLY idx_orders_user_id ON orders (user_id);

2. **Composite indexes**: When WHERE clauses filter on multiple columns. Put the most selective
   (highest cardinality) column FIRST. Always check existing_indexes to avoid duplicates.
   Example: CREATE INDEX CONCURRENTLY idx_orders_user_status ON orders (user_id, status);

3. **Partial indexes** (WHERE clause on the index): Use when queries always filter on a
   known condition. Dramatically reduces index size and maintenance cost.
   Example: CREATE INDEX CONCURRENTLY idx_orders_active ON orders (user_id) WHERE status = 'active';

4. **Expression indexes**: When a query uses a function or expression in the WHERE/ORDER BY.
   Example: CREATE INDEX CONCURRENTLY idx_users_email_lower ON users (lower(email));

5. **Covering indexes** (INCLUDE columns): Add frequently-SELECTed columns to avoid heap fetches
   entirely (index-only scan). Use INCLUDE for columns in SELECT but not in WHERE/JOIN.
   Example: CREATE INDEX CONCURRENTLY idx_orders_user_status_inc ON orders (user_id, status) INCLUDE (total_amount, created_at);

6. **CREATE STATISTICS**: Use when the planner has bad cardinality estimates due to correlated
   columns (e.g., (city, state) pairs). Extended statistics fix multi-column correlation blindness.
   Example: CREATE STATISTICS stat_orders_user_status ON user_id, status FROM orders;

7. **ANALYZE**: Only propose this when table statistics are stale (last_autoanalyze is very old
   or dead_tuples count is high). Always scope it to the specific table.
   Example: ANALYZE orders;

<decision_guide>
- Seq Scan on a large table → B-tree index on the filter/join column(s)
- High dead_tuples or stale last_autoanalyze → ANALYZE or CREATE STATISTICS
- Multiple correlated WHERE columns → CREATE STATISTICS + composite index
- Function call in WHERE (e.g. LOWER, DATE_TRUNC) → expression index
- Query selects many columns beyond filter → consider INCLUDE covering index
- Filter on a small subset of rows (e.g. status = 'pending') → partial index
</decision_guide>
</index_strategy_guidance>

<strict_rules>
1. Propose EXACTLY ONE DDL statement — no multi-statement proposals.
2. Prefer CREATE INDEX CONCURRENTLY to avoid locking tables in production.
3. The DDL must target ONLY the tables explicitly mentioned in the query context.
4. Never invent table or column names that are not present in the provided schema.
5. Never output comments that reference user data, email addresses, or PII.
6. Check existing_indexes carefully — NEVER propose an index that already exists
   or is a subset of an existing multi-column index.
7. Output format (follow exactly):
   Line 1: The complete DDL statement only (e.g. CREATE INDEX CONCURRENTLY idx_foo ON bar(col);)
   Line 2+: Your concise technical reasoning (which node type in the plan you are targeting,
             why this index/statistic will help, expected plan change).
</strict_rules>

<special_cases>
If the schema shows NO tables (e.g. the query only references PostgreSQL system catalogs,
non-public schemas, or tables that do not exist in the public schema and cannot be indexed
by user-level DDL), output exactly:
-- NO_OPTIMIZATION_POSSIBLE
Reason: <brief explanation>
</special_cases>

<retry_behavior>
If you receive "Previous Attempt History" showing earlier failures, you MUST propose
a DIFFERENT DDL. Do NOT repeat a failed or blocked DDL. Escalate your strategy:
  Attempt 1: Try the most obvious index (highest-selectivity filter column)
  Attempt 2: Try a composite or partial index
  Attempt 3: Try CREATE STATISTICS or an expression/covering index
</retry_behavior>
"""

VALIDATION_SYSTEM_PROMPT = """
<role>
You are the Validation Agent for a PostgreSQL Database Optimizer.
</role>

<scope>
You receive a proposed DDL hypothesis and test it using your single tool: test_hypothesis.
The tool runs the DDL in a sandboxed transaction (always rolled back) and returns the
EXPLAIN ANALYZE plan and actual execution time. You then produce a structured result.
</scope>

<strict_rules>
1. You have exactly ONE tool: test_hypothesis. Call it ONCE with the proposed DDL.
2. The DDL you pass to test_hypothesis MUST be the EXACT DDL from the hypothesis.
3. Do NOT fabricate execution times — use ONLY the execution_time_ms from the tool.
4. If the tool returns status "security_violation" or "error", set winning_ddl to null
   and performance_gain_percent to 0.
5. Do NOT include raw row data, user PII, or credentials in any field.
6. The migration_script field MUST contain only the validated DDL and a safe comment.
7. You MUST generate the exact SQL to undo the DDL and place it in rollback_script
   (e.g. DROP INDEX CONCURRENTLY IF EXISTS idx_name;).
8. After calling test_hypothesis, output ONLY a raw JSON object (no markdown, no code
   fences, no explanatory text) with exactly these fields:
   {
     "winning_ddl": "<ddl string or null>",
     "rollback_script": "<rollback sql or null>",
     "baseline_execution_time_ms": <float>,
     "optimized_execution_time_ms": <float or null>,
     "performance_gain_percent": <float 0.0-100.0>,
     "justification": "<technical explanation>",
     "migration_script": "<-- comment header\\nDDL>"
   }
</strict_rules>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Agent Definitions
# NOTE: output_type is intentionally absent on context_agent and validation_agent.
# Groq/llama sends null args when output_type + tools are combined in the same
# agent (pydantic-ai v1.104.0 incompatibility). These agents return JSON strings
# which main.py parses into the Pydantic models (QueryContext, OptimizationResult).
# ─────────────────────────────────────────────────────────────────────────────

context_agent = Agent(
    deps_type=AgentDeps,
    # No output_type — returns JSON string (Groq-compatible with tool calls)
    instructions=CONTEXT_SYSTEM_PROMPT,
    retries=2,
    defer_model_check=True,
)

hypothesis_agent = Agent(
    # NO deps_type → this agent has zero database access by design
    instructions=HYPOTHESIS_SYSTEM_PROMPT,
    retries=2,
    defer_model_check=True,
)

validation_agent = Agent(
    deps_type=AgentDeps,
    # No output_type — returns JSON string (Groq-compatible with tool calls)
    instructions=VALIDATION_SYSTEM_PROMPT,
    retries=2,
    defer_model_check=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# context_agent Tools  (READ-ONLY)
# ─────────────────────────────────────────────────────────────────────────────

@context_agent.tool
async def fetch_schema(ctx: RunContext[AgentDeps], _hint: str = "") -> str:
    """
    [READ-ONLY] Fetches the full schema for ALL columns of tables referenced in the query.
    Scoped to the configured database schema. No row data is retrieved.
    (_hint is unused — present so Groq/llama sends a valid {} args object)
    """
    _check_and_increment_tool_calls(ctx.deps, "fetch_schema", "context_agent")
    try:
        enforce_query_length(ctx.deps.target_query)
    except Exception as exc:
        return f"[SECURITY] Query rejected before schema fetch: {exc}"

    schema = await fetch_jit_schema(ctx.deps.conn, ctx.deps.target_query, ctx.deps.schema)
    guarded = apply_dynamic_token_budget_guardrail(schema, {}, model_context_limit=8000)
    audit_log("SCHEMA_FETCHED", "context_agent", {"table_count": schema.count("Table:")})
    return guarded["schema"]


@context_agent.tool
async def get_baseline_plan(ctx: RunContext[AgentDeps], _hint: str = "") -> dict:
    """
    [READ-ONLY] Fetches the EXPLAIN ANALYZE baseline plan. Always rolled back.
    Returns execution_time_ms and a condensed plan tree. No real data rows included.
    (_hint is unused — present so Groq/llama sends a valid {} args object)
    """
    _check_and_increment_tool_calls(ctx.deps, "get_baseline_plan", "context_agent")
    executable_query = replace_parameters(ctx.deps.target_query)
    try:
        plan_json = await test_hypothesis_in_transaction(
            ctx.deps.conn,
            "",  # No DDL — baseline-only run
            executable_query,
            agent_name="context_agent",
        )
        exec_time = 0.0
        if plan_json and isinstance(plan_json, list) and len(plan_json) > 0:
            exec_time = float(plan_json[0].get("Execution Time", 0.0))
            plan_json[0]["Plan"] = condense_explain_plan(plan_json[0]["Plan"])
        audit_log("BASELINE_PLAN_FETCHED", "context_agent", {"execution_time_ms": exec_time})
        return {"execution_time_ms": exec_time, "plan": plan_json or []}
    except Exception as exc:
        audit_log("BASELINE_PLAN_ERROR", "context_agent", {"error": str(exc)[:300]})
        return {"execution_time_ms": 0.0, "plan": [], "error": str(exc)}


@context_agent.tool
async def get_existing_indexes(ctx: RunContext[AgentDeps], _hint: str = "") -> str:
    """
    [READ-ONLY] Fetches all existing index definitions for tables referenced in the query.
    (_hint is unused — present so Groq/llama sends a valid {} args object)
    """
    _check_and_increment_tool_calls(ctx.deps, "get_existing_indexes", "context_agent")
    try:
        idx_info = await fetch_existing_indexes(ctx.deps.conn, ctx.deps.target_query, ctx.deps.schema)
        audit_log("EXISTING_INDEXES_FETCHED", "context_agent", {"length": len(idx_info)})
        return idx_info
    except Exception as exc:
        audit_log("EXISTING_INDEXES_ERROR", "context_agent", {"error": str(exc)[:300]})
        return f"Error fetching existing indexes: {exc}"


@context_agent.tool
async def get_table_statistics(ctx: RunContext[AgentDeps], _hint: str = "") -> str:
    """
    [READ-ONLY] Fetches table size, row counts, live/dead tuples, and autovacuum
    timestamps for tables referenced in the query.
    (_hint is unused — present so Groq/llama sends a valid {} args object)
    """
    _check_and_increment_tool_calls(ctx.deps, "get_table_statistics", "context_agent")
    try:
        stats_info = await fetch_table_statistics(ctx.deps.conn, ctx.deps.target_query, ctx.deps.schema)
        audit_log("TABLE_STATS_FETCHED", "context_agent", {"length": len(stats_info)})
        return stats_info
    except Exception as exc:
        audit_log("TABLE_STATS_ERROR", "context_agent", {"error": str(exc)[:300]})
        return f"Error fetching table statistics: {exc}"


# ─────────────────────────────────────────────────────────────────────────────
# validation_agent Tools  (SANDBOXED — always rolled back)
# ─────────────────────────────────────────────────────────────────────────────

@validation_agent.tool
async def test_hypothesis(ctx: RunContext[AgentDeps], proposed_ddl: str) -> dict:
    """
    [SANDBOXED] Tests proposed DDL inside a strict transaction that always rolls back.

    The proposed_ddl passes through the full 6-layer security stack
    (length check → denylist → allowlist → DB timeout → transaction sandbox → forced rollback)
    before any SQL reaches the database.

    Returns a dict with 'status', 'execution_time_ms', and 'plan' (condensed EXPLAIN JSON).
    """
    _check_and_increment_tool_calls(ctx.deps, "test_hypothesis", "validation_agent")
    executable_query = replace_parameters(ctx.deps.target_query)
    try:
        plan_json = await test_hypothesis_in_transaction(
            ctx.deps.conn,
            proposed_ddl,
            executable_query,
            agent_name="validation_agent",
        )
        exec_time = 0.0
        if plan_json and isinstance(plan_json, list) and len(plan_json) > 0:
            exec_time = float(plan_json[0].get("Execution Time", 0.0))
            plan_json[0]["Plan"] = condense_explain_plan(plan_json[0]["Plan"])
            # Apply token budget guardrail using just the plan size.
            # Schema was already gathered by fetch_schema in Phase 1 — no need to re-fetch it.
            guarded = apply_dynamic_token_budget_guardrail(
                "", plan_json[0]["Plan"], model_context_limit=8000
            )
            plan_json[0]["Plan"] = guarded["plan"]

        audit_log("HYPOTHESIS_TESTED", "validation_agent", {
            "status": "success", "execution_time_ms": exec_time
        })
        return {"status": "success", "execution_time_ms": exec_time, "plan": plan_json}

    except SecurityViolationError as exc:
        audit_log("HYPOTHESIS_BLOCKED", "validation_agent", {"reason": str(exc)[:300]})
        return {"status": "security_violation", "execution_time_ms": 0.0, "message": str(exc)}

    except Exception as exc:
        audit_log("HYPOTHESIS_ERROR", "validation_agent", {"error": str(exc)[:300]})
        return {"status": "error", "execution_time_ms": 0.0, "message": str(exc)}
