"""
main.py
=======
Orchestrates the three-agent optimization pipeline:

  Phase 1 — context_agent    : gathers schema, plan, indexes, stats via READ-ONLY tools
  Phase 2 — hypothesis_agent : pure-reasoning DDL proposal (no DB tools)
  Phase 3 — validation_agent : sandboxed DDL testing via security-gated tool

Pipeline is iterative: if a hypothesis fails, the failure is fed back into the
hypothesis_agent for a new attempt (up to max_attempts times).

Security Controls Applied Here
───────────────────────────────
• LLM-facing prompts use only the PII-scrubbed copy of the query.
• The original query is used ONLY by DB-facing tools (never sent to the LLM directly).
• All agent runs are audit-logged with their phase and attempt number.
• The context_agent / validation_agent results are JSON strings parsed with fallbacks
  (pydantic-ai v1.104.x + Groq incompatibility between structured output + tool calls).
"""

import asyncio
import json
import os
import re
import sys
import datetime
from typing import Any, Optional

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from src.config import load_config
from src.models import QueryContext, OptimizationResult
from src.telemetry import (
    get_db_connection,
    fetch_slowest_query,
    replace_parameters,
    fetch_jit_schema,
    fetch_existing_indexes,
    fetch_table_statistics,
    condense_explain_plan,
    apply_dynamic_token_budget_guardrail,
)
from src.agent import context_agent, hypothesis_agent, validation_agent, AgentDeps
from src.security_guardrails import (
    audit_log,
    scrub_pii_from_query,
    enforce_query_length,
    mask_connection_uri,
    StructuralLimitError,
)
from src.transaction_manager import test_hypothesis_in_transaction
from pydantic_ai.models import infer_model
from pydantic_ai.providers import infer_provider
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.exceptions import ModelHTTPError

app = typer.Typer()
console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Model Factory
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_base_url(provider_name: str, base_url: str | None) -> str | None:
    if not base_url:
        return None
    if provider_name != "ollama" and base_url == "http://localhost:11434":
        return None
    return base_url


def _seed_env_for_provider(provider_name: str, api_key: str | None, base_url: str | None) -> None:
    env_prefix = provider_name.upper().replace("-", "_").replace("/", "_")
    if api_key:
        os.environ.setdefault(f"{env_prefix}_API_KEY", api_key)
    if base_url:
        os.environ.setdefault(f"{env_prefix}_BASE_URL", base_url)


def build_model(config):
    provider_name = (config.llm.provider or "openai").strip().lower()
    if not provider_name:
        provider_name = "openai"
    if provider_name == "openai":
        provider_name = "openai-chat"

    model_name = config.llm.model_name
    model_id = model_name if ":" in model_name else f"{provider_name}:{model_name}"

    def provider_factory(requested: str):
        normalized = requested.removeprefix("gateway/").lower()
        base_url = _normalize_base_url(normalized, config.llm.base_url)

        if normalized in ("openai", "openai-chat", "openai-responses"):
            return OpenAIProvider(base_url=base_url, api_key=config.llm.api_key)
        if normalized == "groq":
            from pydantic_ai.providers.groq import GroqProvider
            return GroqProvider(api_key=config.llm.api_key, base_url=base_url)
        if normalized == "ollama":
            return OllamaProvider(base_url=base_url, api_key=config.llm.api_key)

        _seed_env_for_provider(normalized, config.llm.api_key, base_url)
        return infer_provider(requested)

    return infer_model(model_id, provider_factory=provider_factory)


# ─────────────────────────────────────────────────────────────────────────────
# Output Parsing Helpers
# Agents return plain JSON strings (no output_type) to avoid the pydantic-ai
# v1.104.x + Groq bug where null args are sent when output_type + tools co-exist.
# ─────────────────────────────────────────────────────────────────────────────

def _extract_json_from_llm_output(text: str) -> dict:
    """
    Robustly extracts a JSON object from LLM text output.
    Handles markdown code fences, leading/trailing prose, and partial outputs.
    """
    if not text:
        return {}
    text = text.strip()
    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    text = re.sub(r'^```(?:json)?\s*\n?', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n?```\s*$', '', text, flags=re.MULTILINE)
    # Find the outermost JSON object
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        return json.loads(candidate)
    return json.loads(text)  # Let it raise if truly unparseable


async def _gather_context_fallback(
    conn, target_query: str, executable_query: str
) -> QueryContext:
    """
    Python fallback for context gathering — used when context_agent JSON is unparseable.
    Calls the same underlying telemetry functions directly.
    """
    audit_log("CONTEXT_FALLBACK", "main", {"reason": "agent JSON parse failed"})
    schema_details = "No schema available."
    baseline_plan: list = []
    baseline_exec_time = 0.0
    existing_indexes = "Not available."
    table_statistics = "Not available."

    try:
        schema_details = await fetch_jit_schema(conn, target_query)
    except Exception as e:
        schema_details = f"Schema fetch error: {e}"

    try:
        plan_raw = await test_hypothesis_in_transaction(
            conn, "", executable_query, agent_name="main_fallback"
        )
        if plan_raw and isinstance(plan_raw, list) and len(plan_raw) > 0:
            baseline_exec_time = float(plan_raw[0].get("Execution Time", 0.0))
            plan_raw[0]["Plan"] = condense_explain_plan(plan_raw[0]["Plan"])
        baseline_plan = plan_raw or []
    except Exception:
        pass

    try:
        existing_indexes = await fetch_existing_indexes(conn, target_query)
    except Exception:
        pass

    try:
        table_statistics = await fetch_table_statistics(conn, target_query)
    except Exception:
        pass

    return QueryContext(
        schema_details=schema_details,
        baseline_plan=baseline_plan,
        existing_indexes=existing_indexes,
        table_statistics=table_statistics,
    ), baseline_exec_time


# ─────────────────────────────────────────────────────────────────────────────
# Plan / Result Analysis Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_total_cost(plan_json: Any) -> float:
    try:
        if plan_json and isinstance(plan_json, list) and len(plan_json) > 0:
            plan = plan_json[0].get("Plan", {})
            return float(plan.get("Total Cost", 0.0))
    except Exception:
        pass
    return 0.0


def _find_scan_types(plan: Any) -> list:
    scans = []
    if isinstance(plan, list):
        for p in plan:
            scans.extend(_find_scan_types(p))
    elif isinstance(plan, dict):
        node_type = plan.get("Node Type", "")
        if "Scan" in node_type:
            rel = plan.get("Relation Name", "")
            scans.append(f"{node_type} on {rel}" if rel else node_type)
        if "Plans" in plan:
            scans.extend(_find_scan_types(plan["Plans"]))
    return scans


def _generate_rollback_script(ddl: str) -> str:
    """Generate the appropriate DROP/rollback SQL for a given CREATE DDL."""
    match = re.search(
        r'CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?(\w+)',
        ddl, re.IGNORECASE
    )
    if match:
        return f"DROP INDEX CONCURRENTLY IF EXISTS {match.group(1)};"
    match = re.search(
        r'CREATE\s+STATISTICS\s+(?:IF\s+NOT\s+EXISTS\s+)?(\w+)',
        ddl, re.IGNORECASE
    )
    if match:
        return f"DROP STATISTICS IF EXISTS {match.group(1)};"
    return f"-- Manual rollback required for: {ddl[:100]}"


def _export_migration(
    winning_ddl: str, rollback_script: str, config_path: str = "agent-config.yaml"
) -> tuple[str, str]:
    # A4: Resolve migrations dir relative to config file, not CWD.
    # This ensures consistent output regardless of where the user runs the command.
    config_dir = os.path.dirname(os.path.abspath(config_path))
    migrations_dir = os.path.join(config_dir, "migrations")
    os.makedirs(migrations_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    up_filename = os.path.join(migrations_dir, f"{timestamp}_optimize_up.sql")
    down_filename = os.path.join(migrations_dir, f"{timestamp}_optimize_down.sql")
    with open(up_filename, "w", encoding="utf-8") as f:
        f.write(
            f"-- Migration UP: Applied optimization\n"
            f"-- Generated by DB Optimizer Agentic Pipeline\n\n"
            f"{winning_ddl}\n"
        )
    with open(down_filename, "w", encoding="utf-8") as f:
        f.write(
            f"-- Migration DOWN: Rollback optimization\n"
            f"-- Generated by DB Optimizer Agentic Pipeline\n\n"
            f"{rollback_script or '-- No rollback script provided'}\n"
        )
    return up_filename, down_filename


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def optimize(
    config_path: str = typer.Option("agent-config.yaml", help="Path to config file"),
    query: str = typer.Option(None, "--query", "-q", help="Direct query string to optimize"),
    file: str = typer.Option(None, "--file", "-f", help="Path to a SQL file containing the query to optimize"),
):
    """
    Finds the slowest query, or optimizes a specific user-provided query.
    """
    asyncio.run(async_optimize(config_path, query, file))


async def async_optimize(config_path: str, query_str: str = None, file_path: str = None):
    try:
        config = load_config(config_path)
    except Exception as e:
        console.print(f"[bold red]Configuration Error:[/bold red] {e}")
        raise SystemExit(1)

    model = build_model(config)

    masked_uri = mask_connection_uri(config.database.connection_uri)
    console.print(f"[bold blue]Connecting to Target Database:[/bold blue] {masked_uri}")
    audit_log("PIPELINE_START", "main", {"masked_uri": masked_uri})
    try:
        conn = await get_db_connection(config.database.connection_uri)
    except Exception as e:
        console.print(f"[bold red]Failed to connect to database:[/bold red] {e}")
        audit_log("DB_CONNECT_FAILED", "main", {"error": str(e)[:200]})
        raise SystemExit(1)

    # A1: Wrap the entire pipeline in a global timeout to prevent hung LLM calls
    # from holding a DB connection open indefinitely.
    _PIPELINE_TIMEOUT_SECS = int(os.environ.get("DB_OPTIMIZER_TIMEOUT", "600"))  # 10 min default
    try:
        await asyncio.wait_for(_run_pipeline(conn, config, model, query_str, file_path), timeout=_PIPELINE_TIMEOUT_SECS)
    except asyncio.TimeoutError:
        audit_log("PIPELINE_TIMEOUT", "main", {"timeout_secs": _PIPELINE_TIMEOUT_SECS})
        console.print(
            f"\n[bold red]\u23f1 Pipeline timed out after {_PIPELINE_TIMEOUT_SECS}s.[/bold red]\n"
            f"   Set DB_OPTIMIZER_TIMEOUT env var to increase the limit."
        )
    finally:
        await conn.close()
        audit_log("PIPELINE_END", "main", {"status": "connection_closed"})
        console.print("[dim]Database connection closed safely.[/dim]")


async def _run_pipeline(conn, config, model, query_str, file_path):
    """Inner pipeline coroutine — separated so the outer function can apply a global timeout."""

    try:
        target_query = None
        mean_time = 0.0

        if query_str:
            target_query = query_str.strip()
            console.print("[bold green]Using user-provided query string directly.[/bold green]")
        elif file_path:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    target_query = f.read().strip()
                console.print(f"[bold green]Loaded target query from file: {file_path}[/bold green]")
            except Exception as e:
                console.print(f"[bold red]Failed to read query file {file_path}: {e}[/bold red]")
                raise SystemExit(1)
        else:
            console.print(f"[bold blue]Fetching single worst query (threshold: {config.database.slow_query_threshold_ms}ms)...[/bold blue]")
            slow_query_data = await fetch_slowest_query(conn, config.database.slow_query_threshold_ms)

            if not slow_query_data:
                console.print("[bold green]No slow queries found exceeding the threshold![/bold green]")
                return

            target_query = slow_query_data['query']
            mean_time = slow_query_data['mean_time_ms']

        # ── L4: Structural length guard before any LLM exposure ────────────────
        try:
            enforce_query_length(target_query)
        except StructuralLimitError as e:
            console.print(f"[bold red]Query rejected by security guardrail:[/bold red] {e}")
            audit_log("QUERY_REJECTED", "main", {"reason": str(e)})
            return

        # ── L5: PII scrub for LLM-facing prompt copy ──────────────────────────
        scrubbed_query = scrub_pii_from_query(target_query)
        executable_query = replace_parameters(target_query)

        console.print(f"[bold red]Bottleneck Found![/bold red] Mean execution time: {mean_time:.2f}ms")
        console.print(f"Query (literals redacted):\n{scrubbed_query}")
        audit_log("QUERY_SELECTED", "main", {"mean_time_ms": mean_time})

        # ── Phase 1: Context Gathering (context_agent) ─────────────────────────
        console.print("\n[bold yellow]Phase 1: Gathering Context (Agentic)...[/bold yellow]")
        audit_log("PHASE_START", "main", {"phase": 1, "name": "context_gathering"})

        deps = AgentDeps(conn=conn, target_query=target_query)
        context_prompt = (
            f"Gather the schema, baseline plan, existing indexes, and table statistics "
            f"for this query:\n{scrubbed_query}"
        )

        query_context: Optional[QueryContext] = None
        baseline_exec_time_ms: float = mean_time  # fallback to pg_stat_statements mean

        try:
            context_result = await context_agent.run(
                context_prompt,
                deps=deps,
                model=model,
                model_settings={"parallel_tool_calls": False},
            )
            raw_output = context_result.output

            ctx_data = _extract_json_from_llm_output(raw_output)
            query_context = QueryContext(
                schema_details=ctx_data.get("schema_details", "No schema available."),
                baseline_plan=ctx_data.get("baseline_plan", []),
                existing_indexes=ctx_data.get("existing_indexes", "Not available."),
                table_statistics=ctx_data.get("table_statistics", "Not available."),
            )
            baseline_exec_time_ms = float(ctx_data.get("baseline_execution_time_ms", mean_time))

            if (
                ctx_data.get("schema_details", "") in ("", "No schema available.")
                and not ctx_data.get("baseline_plan")
            ):
                console.print(
                    "[yellow]Warning: context agent returned empty context — "
                    "hypothesis quality may be reduced.[/yellow]"
                )
                audit_log("CONTEXT_EMPTY", "main", {"reason": "all fields at defaults"})

            audit_log("PHASE_COMPLETE", "main", {
                "phase": 1,
                "status": "ok",
                "baseline_exec_time_ms": baseline_exec_time_ms,
            })
            console.print(
                f"[dim]Context gathered. Baseline execution time: {baseline_exec_time_ms:.2f}ms[/dim]"
            )

        except ModelHTTPError:
            raise  # Rate limits / auth errors — propagate to outer handler

        except (json.JSONDecodeError, ValidationError, KeyError) as e:
            console.print(
                f"[yellow]Context agent output parse error ({type(e).__name__}). "
                f"Falling back to direct DB context gathering.[/yellow]"
            )
            audit_log("PHASE_FALLBACK", "main", {"phase": 1, "reason": str(e)[:200]})
            result = await _gather_context_fallback(conn, target_query, executable_query)
            query_context, baseline_exec_time_ms = result
            if baseline_exec_time_ms == 0.0:
                baseline_exec_time_ms = mean_time

        except Exception as e:
            console.print(
                f"[yellow]Context agent error ({type(e).__name__}: {str(e)[:80]}). "
                f"Falling back to direct DB context gathering.[/yellow]"
            )
            audit_log("PHASE_FALLBACK", "main", {"phase": 1, "reason": str(e)[:200]})
            result = await _gather_context_fallback(conn, target_query, executable_query)
            query_context, baseline_exec_time_ms = result
            if baseline_exec_time_ms == 0.0:
                baseline_exec_time_ms = mean_time

        # ── Phase 2 & 3: Iterative Hypothesis → Validation Loop ───────────────
        max_attempts = 3
        attempt_history: list = []
        opt_result: Optional[OptimizationResult] = None

        for attempt in range(1, max_attempts + 1):
            # ── Phase 2: Hypothesis Generation ────────────────────────────────
            console.print(f"\n[bold yellow]Iteration {attempt}/{max_attempts}: Generating Hypothesis...[/bold yellow]")
            audit_log("PHASE_START", "main", {"phase": 2, "attempt": attempt})

            history_text = ""
            if attempt_history:
                history_text = "\n### Previous Attempt History & Feedback:\n"
                for idx, hist in enumerate(attempt_history, 1):
                    history_text += (
                        f"{idx}. Proposed DDL: {hist['ddl']}\n"
                        f"   Outcome: {hist['outcome']}\n"
                        f"   Feedback: {hist['details']}\n\n"
                    )
                history_text += "IMPORTANT: Do NOT propose any DDL listed above. Try a different strategy.\n"

            hypothesis_prompt = f"""Target Query (literals redacted for privacy):
    {scrubbed_query}

    Schema Details:
    {query_context.schema_details}

    Existing Indexes:
    {query_context.existing_indexes}

    Table Size & Row Count Statistics:
    {query_context.table_statistics}

    Baseline Execution Plan:
    {json.dumps(query_context.baseline_plan, separators=(',', ':'))}

    Baseline Execution Time: {baseline_exec_time_ms:.2f} ms
    {history_text}
    Propose ONE optimization DDL statement with concise technical reasoning.
    """

            hypothesis_result = await hypothesis_agent.run(
                hypothesis_prompt,
                model=model,
            )
            proposed_hypothesis = hypothesis_result.output or ""
            audit_log("PHASE_COMPLETE", "main", {"phase": 2, "attempt": attempt})

            # Robustly extract the DDL — scan all lines for the first DDL verb.
            _DDL_PREFIXES = (
                "CREATE INDEX", "CREATE UNIQUE INDEX", "CREATE STATISTICS",
                "ANALYZE", "-- NO_OPTIMIZATION_POSSIBLE",
            )
            proposed_ddl = ""
            justification_lines = []
            ddl_found = False
            for _line in proposed_hypothesis.strip().split("\n"):
                _stripped = _line.strip()
                if not ddl_found and any(
                    _stripped.upper().startswith(p) for p in _DDL_PREFIXES
                ):
                    proposed_ddl = _stripped
                    ddl_found = True
                elif ddl_found:
                    justification_lines.append(_line)
            if not proposed_ddl:
                _lines = proposed_hypothesis.strip().split("\n")
                proposed_ddl = _lines[0].strip()
                justification_lines = _lines[1:]
            justification_text = "\n".join(justification_lines).strip()

            if proposed_ddl.startswith("-- NO_OPTIMIZATION_POSSIBLE"):
                console.print("[bold yellow]Hypothesis agent: no index optimization possible for this query type.[/bold yellow]")
                console.print(f"[dim]{justification_text}[/dim]")
                audit_log("NO_OPTIMIZATION_POSSIBLE", "main", {"attempt": attempt})
                break

            # ── Phase 3: Validation (validation_agent) ────────────────────────
            console.print(f"[bold yellow]Iteration {attempt}/{max_attempts}: Validating Hypothesis...[/bold yellow]")
            audit_log("PHASE_START", "main", {"phase": 3, "attempt": attempt})

            deps._tool_call_count = 0  # Reset budget for fresh validation attempt

            validation_prompt = f"""Target Query (literals redacted for privacy):
    {scrubbed_query}

    Proposed DDL Hypothesis:
    {proposed_hypothesis}

    Baseline Execution Time: {baseline_exec_time_ms:.2f} ms

    Call test_hypothesis with the proposed DDL exactly as written above.
    Compare execution_time_ms from the tool result with the baseline.
    Compute performance_gain_percent = ((baseline - optimized) / baseline) * 100.
    Return the JSON result object as specified in your instructions.
    """

            try:
                validation_result = await validation_agent.run(
                    validation_prompt,
                    deps=deps,
                    model=model,
                    model_settings={"parallel_tool_calls": False},
                )
                raw_val = validation_result.output

                val_data = _extract_json_from_llm_output(raw_val)
                opt_result = OptimizationResult(
                    winning_ddl=val_data.get("winning_ddl"),
                    rollback_script=val_data.get("rollback_script") or _generate_rollback_script(proposed_ddl),
                    baseline_execution_time_ms=float(val_data.get("baseline_execution_time_ms", baseline_exec_time_ms)),
                    optimized_execution_time_ms=val_data.get("optimized_execution_time_ms"),
                    performance_gain_percent=float(val_data.get("performance_gain_percent", 0.0)),
                    justification=val_data.get("justification", justification_text),
                    migration_script=val_data.get(
                        "migration_script",
                        f"-- Generated by DB Optimizer Agentic Pipeline\n{proposed_ddl}\n"
                    ),
                )
                audit_log("PHASE_COMPLETE", "main", {
                    "phase": 3, "attempt": attempt, "status": "ok",
                    "perf_gain_pct": opt_result.performance_gain_percent,
                })

            except ModelHTTPError:
                raise  # Rate limits must propagate, not fall back silently

            except (json.JSONDecodeError, ValidationError, Exception) as val_err:
                console.print(
                    f"[yellow]Validation agent JSON parse issue ({type(val_err).__name__}). "
                    f"Running sandbox directly.[/yellow]"
                )
                audit_log("VALIDATION_FALLBACK", "main", {"reason": str(val_err)[:200]})
                try:
                    from src.security_guardrails import validate_proposed_ddl, SecurityViolationError as SVE
                    validate_proposed_ddl(proposed_ddl, agent_name="main_fallback")
                    opt_plan_raw = await test_hypothesis_in_transaction(
                        conn, proposed_ddl, executable_query, agent_name="main_fallback"
                    )
                    opt_exec_time = 0.0
                    if opt_plan_raw and isinstance(opt_plan_raw, list):
                        opt_exec_time = float(opt_plan_raw[0].get("Execution Time", 0.0))
                    perf_gain = (
                        ((baseline_exec_time_ms - opt_exec_time) / baseline_exec_time_ms * 100)
                        if baseline_exec_time_ms > 0 else 0.0
                    )
                    opt_result = OptimizationResult(
                        winning_ddl=proposed_ddl if perf_gain > 0 else None,
                        rollback_script=_generate_rollback_script(proposed_ddl),
                        baseline_execution_time_ms=baseline_exec_time_ms,
                        optimized_execution_time_ms=opt_exec_time,
                        performance_gain_percent=max(0.0, perf_gain),
                        justification=justification_text or "See migration script.",
                        migration_script=f"-- Generated by DB Optimizer\n{proposed_ddl}\n",
                    )
                except SVE as sec_e:
                    opt_result = OptimizationResult(
                        winning_ddl=None, rollback_script=None,
                        baseline_execution_time_ms=baseline_exec_time_ms,
                        optimized_execution_time_ms=None, performance_gain_percent=0.0,
                        justification=f"Security violation: {sec_e}",
                        migration_script="-- No valid migration",
                    )
                except Exception as fb_e:
                    opt_result = OptimizationResult(
                        winning_ddl=None, rollback_script=None,
                        baseline_execution_time_ms=baseline_exec_time_ms,
                        optimized_execution_time_ms=None, performance_gain_percent=0.0,
                        justification=f"Validation error: {fb_e}",
                        migration_script="-- No valid migration",
                    )

            # ── Iteration Decision ─────────────────────────────────────────────
            if opt_result is None:
                break  # Guard against unexpected code paths

            perf_gain = opt_result.performance_gain_percent or 0.0
            winning_ddl = opt_result.winning_ddl

            if winning_ddl and perf_gain > 0.0:
                console.print(
                    f"[bold green]\u2705 Success on iteration {attempt}! "
                    f"Performance gain: {perf_gain:.2f}%[/bold green]"
                )
                audit_log("OPTIMIZATION_SUCCESS", "main", {
                    "attempt": attempt, "perf_gain_pct": perf_gain, "ddl": winning_ddl[:200]
                })
                break
            else:
                outcome_msg = "No performance improvement" if winning_ddl else "DDL blocked or error"
                opt_time = opt_result.optimized_execution_time_ms
                details_msg = (
                    f"Baseline: {opt_result.baseline_execution_time_ms:.2f}ms, "
                    f"Optimized: {f'{opt_time:.2f}ms' if opt_time is not None else 'N/A'}"
                    if winning_ddl else opt_result.justification
                )
                attempt_history.append({
                    "ddl": proposed_ddl,
                    "outcome": outcome_msg,
                    "details": details_msg,
                })
                console.print(f"[bold red]Iteration {attempt}: {outcome_msg} \u2014 {details_msg}[/bold red]")
                audit_log("OPTIMIZATION_ATTEMPT_FAILED", "main", {
                    "attempt": attempt, "reason": outcome_msg
                })
        else:
            console.print(
                "\n[bold red]All optimization attempts exhausted without a successful improvement.[/bold red]"
            )

        # ── Final Output ───────────────────────────────────────────────────────
        console.print("\n[bold green]Optimization Pipeline Complete![/bold green]\n")

        if opt_result and opt_result.winning_ddl and (opt_result.performance_gain_percent or 0.0) > 0.0:
            baseline_cost = _get_total_cost(query_context.baseline_plan)
            baseline_scans = _find_scan_types(query_context.baseline_plan)
            optimized_cost = 0.0
            optimized_scans = []
            try:
                opt_plan = await test_hypothesis_in_transaction(
                    conn, opt_result.winning_ddl, executable_query, agent_name="main"
                )
                optimized_cost = _get_total_cost(opt_plan)
                optimized_scans = _find_scan_types(opt_plan)
            except Exception:
                pass

            table = Table(
                title="\U0001f4ca Side-by-Side Performance Comparison",
                show_header=True,
                header_style="bold magenta",
            )
            table.add_column("Metric", style="cyan")
            table.add_column("Baseline (Before)", style="red")
            table.add_column("Optimized (After)", style="green")
            table.add_column("Improvement", style="bold green")

            perf_gain = opt_result.performance_gain_percent or 0.0
            opt_time = opt_result.optimized_execution_time_ms
            table.add_row(
                "Execution Time",
                f"{opt_result.baseline_execution_time_ms:.2f} ms",
                f"{opt_time:.2f} ms" if opt_time is not None else "N/A",
                f"\U0001f7e2 {perf_gain:.2f}% faster",
            )

            if baseline_cost > 0 and optimized_cost > 0:
                cost_gain = ((baseline_cost - optimized_cost) / baseline_cost) * 100
                table.add_row(
                    "Planner Est. Cost",
                    f"{baseline_cost:.2f}",
                    f"{optimized_cost:.2f}",
                    f"\U0001f7e2 {cost_gain:.2f}% reduction" if cost_gain > 0 else f"\U0001f534 {abs(cost_gain):.2f}% increase",
                )

            b_scans_str = ", ".join(set(baseline_scans)) if baseline_scans else "None"
            o_scans_str = ", ".join(set(optimized_scans)) if optimized_scans else "None"
            change_str = (
                "Index scan utilized"
                if "Index Scan" in o_scans_str and "Index Scan" not in b_scans_str
                else "No structure change"
            )
            table.add_row("Access Scans", b_scans_str, o_scans_str, change_str)
            console.print(table)

            final_markdown = f"""
    ### \U0001f9e0 The Strategy
    {opt_result.justification}

    ### \U0001f6e0\ufe0f Migration Script
    ```sql
    {opt_result.migration_script}
    ```
    """
            console.print(Markdown(final_markdown))

            up_file, down_file = _export_migration(opt_result.winning_ddl, opt_result.rollback_script or "")
            console.print(
                f"\n[bold green]Saved migration files:[/bold green]\n"
                f" - Up:   {up_file}\n"
                f" - Down: {down_file}"
            )

            console.print("\n[bold yellow]Interactive Mode:[/bold yellow]")
            apply_change = typer.confirm(
                "Do you want to apply this migration to the database now?", default=False
            )
            if apply_change:
                try:
                    # Idempotency check — skip if index already exists
                    ddl_upper = opt_result.winning_ddl.upper()
                    if "CREATE" in ddl_upper and "INDEX" in ddl_upper:
                        idx_match = re.search(
                            r'CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?'
                            r'(?:IF\s+NOT\s+EXISTS\s+)?(\w+)',
                            opt_result.winning_ddl, re.IGNORECASE
                        )
                        if idx_match:
                            idx_name = idx_match.group(1)
                            already_exists = await conn.fetchval(
                                "/* db-agent-internal */ "
                                "SELECT 1 FROM pg_indexes WHERE indexname = $1",
                                idx_name
                            )
                            if already_exists:
                                console.print(
                                    f"[bold yellow]\u26a0\ufe0f Index '{idx_name}' already exists \u2014 "
                                    f"skipping apply (already optimized).[/bold yellow]"
                                )
                                audit_log("MIGRATION_SKIPPED", "main", {
                                    "reason": "index already exists", "index": idx_name
                                })
                                return

                    console.print("[bold blue]Executing DDL...[/bold blue]")
                    await conn.execute(opt_result.winning_ddl)
                    console.print("[bold green]Migration successfully applied![/bold green]")
                    audit_log("MIGRATION_APPLIED", "main", {"ddl": opt_result.winning_ddl})
                except Exception as e:
                    console.print(f"[bold red]Failed to apply migration:[/bold red] {e}")
                    audit_log("MIGRATION_APPLY_FAILED", "main", {"error": str(e)})
            else:
                console.print("[yellow]No successful optimization was verified for this query.[/yellow]")

    except ModelHTTPError as e:
        audit_log("PIPELINE_ERROR", "main", {"status_code": e.status_code, "error": str(e)[:300]})
        if e.status_code == 429:
            retry_msg = "a few minutes"
            body = getattr(e, 'body', {})
            if isinstance(body, dict) and 'message' in body:
                msg = body['message']
                import re as _re
                m = _re.search(r'try again in ([\d]+m[\d.]+s|[\d.]+s)', msg)
                if m:
                    retry_msg = m.group(1)
            console.print(
                f"\n[bold yellow]\u23f3 Groq Rate Limit Reached[/bold yellow]\n"
                f"   Model: [cyan]{e.model_name}[/cyan]\n"
                f"   Wait:  [cyan]{retry_msg}[/cyan] then run [bold]uv run db-agent[/bold] again.\n\n"
                f"   [dim]Free tier: 100k tokens/day.  "
                f"Upgrade \u2192 https://console.groq.com/settings/billing[/dim]\n"
                f"   [dim]Or switch to Ollama (free, local): set provider: ollama in agent-config.yaml[/dim]"
            )
        else:
            console.print(f"\n[bold red]LLM API error (HTTP {e.status_code}):[/bold red] {e}")

    except Exception as e:
        audit_log("PIPELINE_ERROR", "main", {"error": str(e)[:300]})
        console.print(f"\n[bold red]Agent encountered an error during optimization:[/bold red] {e}")
    # Note: conn lifecycle (close + audit) is managed by async_optimize's finally block.


if __name__ == "__main__":
    app()
