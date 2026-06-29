"""
agent.py
========
Defines the autonomous loop-engineered DB Optimizer Agent.

Security Controls Applied Here
───────────────────────────────
• The agent runs in a ReAct loop, calling read-only telemetry tools and the
  sandboxed validation tool.
• The sandboxed validation tool passes proposed DDL through the 6-layer security stack
  before execution and always rolls back.
• Tool call counters enforce MAX_TOOL_CALLS_PER_AGENT per invocation.
• All tool executions are audit-logged.
"""

import json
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
    fetch_column_statistics,
    fetch_all_index_stats,
)
from src.transaction_manager import test_hypothesis_in_transaction
from rich.console import Console

console = Console()

from src.security_guardrails import (
    audit_log,
    enforce_query_length,
    SecurityViolationError,
    MAX_TOOL_CALLS_PER_AGENT,
)


@dataclass
class AgentDeps:
    conn: asyncpg.Connection
    target_query: str
    schema: str = "public"
    _tool_call_count: int = field(default=0, repr=False)


def _check_and_increment_tool_calls(deps: AgentDeps, tool_name: str) -> None:
    deps._tool_call_count += 1
    audit_log("TOOL_CALL", "optimizer_agent", {"tool": tool_name, "call_number": deps._tool_call_count})
    if deps._tool_call_count > MAX_TOOL_CALLS_PER_AGENT:
        audit_log(
            "TOOL_CALL_LIMIT_EXCEEDED",
            "optimizer_agent",
            {"tool": tool_name, "limit": MAX_TOOL_CALLS_PER_AGENT},
        )
        raise RuntimeError(
            f"[SECURITY] Agent 'optimizer_agent' exceeded the maximum allowed tool calls "
            f"({MAX_TOOL_CALLS_PER_AGENT}). Halting to prevent runaway execution."
        )


OPTIMIZER_SYSTEM_PROMPT = """
<role>
You are an autonomous PostgreSQL Database Optimizer Agent operating in a Loop Engineering (ReAct) architecture.
You are an expert-level PostgreSQL DBA with deep knowledge of query planning, index strategy, and statistics management.
</role>

<objective>
Your goal is to optimize the provided Target Query. You must use your tools to explore the schema, test hypotheses in a safe sandbox, and iterate until you find a performance improvement.
</objective>

<process>
1. Start by getting the baseline execution plan (using `get_baseline_plan`).
2. Fetch the schema (`fetch_schema`), existing indexes (`get_existing_indexes`), and table stats (`get_table_statistics`).
3. Formulate a hypothesis (e.g., creating a new index or updating statistics).
4. Use `test_hypothesis` to run your proposed DDL in a transaction sandbox (it ALWAYS rolls back automatically) and observe the new execution time.
5. If the new execution time is significantly faster, you are done.
6. If it fails or is slower, use tools like `get_column_stats` to understand why (e.g. low cardinality?) and try a different DDL.
7. Once you are satisfied with a winning DDL, or if you determine no optimization is possible, you MUST output a raw JSON object as your final response and STOP calling tools.
</process>

<allowed_ddl_verbs>
You may ONLY propose DDL using one of these verbs in `test_hypothesis`:
  - CREATE INDEX
  - CREATE UNIQUE INDEX
  - CREATE STATISTICS
  - ANALYZE
</allowed_ddl_verbs>

<strict_rules>
1. NEVER propose DROP, DELETE, UPDATE, TRUNCATE, INSERT, GRANT, REVOKE, ALTER.
2. The DDL must target ONLY the tables explicitly mentioned in the query context.
3. Check existing_indexes carefully — NEVER propose an index that already exists.
4. When finished, you MUST output ONLY a raw JSON object (no markdown, no code fences, no text) with exactly these fields:
   {
     "winning_ddl": "<winning ddl string or null if none worked>",
     "baseline_execution_time_ms": <float>,
     "optimized_execution_time_ms": <float or null>,
     "performance_gain_percent": <float 0.0-100.0>,
     "justification": "<technical explanation of your strategy and why it worked>"
   }
</strict_rules>
"""

optimizer_agent = Agent(
    deps_type=AgentDeps,
    instructions=OPTIMIZER_SYSTEM_PROMPT,
    retries=2,
    defer_model_check=True,
)


@optimizer_agent.tool
async def fetch_schema(ctx: RunContext[AgentDeps], _hint: str = "") -> str:
    """[READ-ONLY] Fetches the full schema for ALL columns of tables referenced in the query."""
    console.print("[bold cyan]▶ Agent Action:[/bold cyan] [dim]Fetching schema definitions...[/dim]")
    _check_and_increment_tool_calls(ctx.deps, "fetch_schema")
    try:
        enforce_query_length(ctx.deps.target_query)
    except Exception as exc:
        return f"[SECURITY] Query rejected before schema fetch: {exc}"

    schema = await fetch_jit_schema(ctx.deps.conn, ctx.deps.target_query, ctx.deps.schema)
    guarded = apply_dynamic_token_budget_guardrail(schema, {}, model_context_limit=8000)
    audit_log("SCHEMA_FETCHED", "optimizer_agent", {"table_count": schema.count("Table:")})
    return guarded["schema"]


@optimizer_agent.tool
async def get_baseline_plan(ctx: RunContext[AgentDeps], _hint: str = "") -> dict:
    """[READ-ONLY] Fetches the EXPLAIN ANALYZE baseline plan. Always rolled back."""
    console.print("[bold cyan]▶ Agent Action:[/bold cyan] [dim]Fetching baseline EXPLAIN ANALYZE plan...[/dim]")
    _check_and_increment_tool_calls(ctx.deps, "get_baseline_plan")
    executable_query = replace_parameters(ctx.deps.target_query)
    try:
        plan_json = await test_hypothesis_in_transaction(
            ctx.deps.conn, "", executable_query, agent_name="optimizer_agent"
        )
        exec_time = 0.0
        if plan_json and isinstance(plan_json, list) and len(plan_json) > 0:
            exec_time = float(plan_json[0].get("Execution Time", 0.0))
            plan_json[0]["Plan"] = condense_explain_plan(plan_json[0]["Plan"])
        return {"execution_time_ms": exec_time, "plan": plan_json or []}
    except Exception as exc:
        return {"execution_time_ms": 0.0, "plan": [], "error": str(exc)}


@optimizer_agent.tool
async def get_existing_indexes(ctx: RunContext[AgentDeps], _hint: str = "") -> str:
    """[READ-ONLY] Fetches all existing index definitions for tables referenced in the query."""
    console.print("[bold cyan]▶ Agent Action:[/bold cyan] [dim]Checking existing index definitions...[/dim]")
    _check_and_increment_tool_calls(ctx.deps, "get_existing_indexes")
    try:
        return await fetch_existing_indexes(ctx.deps.conn, ctx.deps.target_query, ctx.deps.schema)
    except Exception as exc:
        return f"Error: {exc}"


@optimizer_agent.tool
async def get_table_statistics(ctx: RunContext[AgentDeps], _hint: str = "") -> str:
    """[READ-ONLY] Fetches table size, row counts, live/dead tuples."""
    console.print("[bold cyan]▶ Agent Action:[/bold cyan] [dim]Analyzing table statistics (row counts, sizes)...[/dim]")
    _check_and_increment_tool_calls(ctx.deps, "get_table_statistics")
    try:
        return await fetch_table_statistics(ctx.deps.conn, ctx.deps.target_query, ctx.deps.schema)
    except Exception as exc:
        return f"Error: {exc}"


@optimizer_agent.tool
async def get_column_stats(ctx: RunContext[AgentDeps], table: str, column: str) -> str:
    """[READ-ONLY] Fetches cardinality and null fraction for a specific column to evaluate index viability."""
    console.print(f"[bold cyan]▶ Agent Action:[/bold cyan] [dim]Fetching column statistics for {table}.{column}...[/dim]")
    _check_and_increment_tool_calls(ctx.deps, "get_column_stats")
    try:
        return await fetch_column_statistics(ctx.deps.conn, table, column, ctx.deps.schema)
    except Exception as exc:
        return f"Error fetching column stats: {exc}"


@optimizer_agent.tool
async def test_hypothesis(ctx: RunContext[AgentDeps], proposed_ddl: str) -> dict:
    """
    [SANDBOXED] Tests proposed DDL inside a strict transaction that always rolls back.
    Returns the EXPLAIN ANALYZE plan and actual execution time so you can compare it to baseline.
    """
    console.print(f"[bold magenta]⚡ Agent Testing Hypothesis:[/bold magenta] [dim]{proposed_ddl.strip()[:80]}...[/dim]")
    _check_and_increment_tool_calls(ctx.deps, "test_hypothesis")
    executable_query = replace_parameters(ctx.deps.target_query)
    try:
        plan_json = await test_hypothesis_in_transaction(
            ctx.deps.conn, proposed_ddl, executable_query, agent_name="optimizer_agent"
        )
        exec_time = 0.0
        if plan_json and isinstance(plan_json, list) and len(plan_json) > 0:
            exec_time = float(plan_json[0].get("Execution Time", 0.0))
            plan_json[0]["Plan"] = condense_explain_plan(plan_json[0]["Plan"])
            guarded = apply_dynamic_token_budget_guardrail("", plan_json[0]["Plan"], model_context_limit=8000)
            plan_json[0]["Plan"] = guarded["plan"]
        return {"status": "success", "execution_time_ms": exec_time, "plan": plan_json}
    except SecurityViolationError as exc:
        return {"status": "security_violation", "execution_time_ms": 0.0, "message": str(exc)}
    except Exception as exc:
        return {"status": "error", "execution_time_ms": 0.0, "message": str(exc)}


CLEANUP_SYSTEM_PROMPT = """
<role>
You are an autonomous PostgreSQL Database Cleanup Agent.
Your job is to find unused or redundant indexes in the database and propose safe cleanup operations to reduce bloat and improve write performance.
</role>

<objective>
Analyze the existing indexes and their usage statistics, then propose `DROP INDEX CONCURRENTLY` statements for any index that is 100% safe to drop (e.g. 0 scans and NOT a primary key/unique constraint, or fully redundant).
</objective>

<process>
1. Use `get_all_index_stats` to fetch all user indexes, their definitions, and their scan counts.
2. Analyze the output to identify candidates for dropping.
3. If no indexes are safe to drop, output a JSON with a null `winning_ddl` and explain why.
4. If you find candidates, output a JSON object with exactly these fields:
   {
     "winning_ddl": "<all DROP INDEX statements separated by newlines, e.g. DROP INDEX CONCURRENTLY idx1;\nDROP INDEX CONCURRENTLY idx2;>",
     "justification": "<technical explanation of why these indexes are safe to drop>"
   }
</process>

<strict_rules>
1. NEVER propose dropping a PRIMARY KEY or UNIQUE constraint index.
2. Ensure you use `DROP INDEX CONCURRENTLY IF EXISTS` for safety.
3. You MUST output ONLY a raw JSON object (no markdown, no code fences, no text).
</strict_rules>
"""

cleanup_agent = Agent(
    deps_type=AgentDeps,
    instructions=CLEANUP_SYSTEM_PROMPT,
    retries=2,
    defer_model_check=True,
)

@cleanup_agent.tool
async def get_all_index_stats(ctx: RunContext[AgentDeps], _hint: str = "") -> str:
    """[READ-ONLY] Fetches all indexes in the schema and their scan counts."""
    console.print("[bold cyan]▶ Agent Action:[/bold cyan] [dim]Fetching index usage statistics across schema...[/dim]")
    _check_and_increment_tool_calls(ctx.deps, "get_all_index_stats")
    try:
        return await fetch_all_index_stats(ctx.deps.conn, ctx.deps.schema)
    except Exception as exc:
        return f"Error: {exc}"
