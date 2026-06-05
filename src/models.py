"""
models.py
=========
Pydantic data models for the DB Optimizer Agent pipeline.

Models
------
QueryContext      — Schema, plan, indexes, and statistics gathered by context_agent.
OptimizationResult — Final validated optimization result from validation_agent.
RunRecord         — Persisted record of a completed optimization run (stored in SQLite history).
"""

from __future__ import annotations

import datetime
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class QueryContext(BaseModel):
    """Context gathered about the query and its environment."""

    schema_details: str = Field(
        ...,
        description="The relevant schema definitions for the queried tables.",
    )
    baseline_plan: List[Dict[str, Any]] = Field(
        ...,
        description="The baseline JSON execution plan for the target query.",
    )
    existing_indexes: str = Field(
        "",
        description="The existing index definitions for the queried tables.",
    )
    table_statistics: str = Field(
        "",
        description="Estimated table statistics (row count, size) for the queried tables.",
    )


class OptimizationResult(BaseModel):
    """The final result containing the best optimization found."""

    winning_ddl: Optional[str] = Field(
        ...,
        description="The validated DDL statement that optimized the query, if any.",
    )
    rollback_script: Optional[str] = Field(
        None,
        description="The SQL statement to rollback the winning DDL.",
    )
    baseline_execution_time_ms: float = Field(
        ...,
        description="Execution time before optimization.",
    )
    optimized_execution_time_ms: Optional[float] = Field(
        ...,
        description="Execution time after optimization.",
    )
    performance_gain_percent: Optional[float] = Field(
        ...,
        description="The percentage improvement.",
    )
    justification: str = Field(
        ...,
        description="Explanation of the bottleneck and how the proposed change resolves it.",
    )
    migration_script: str = Field(
        ...,
        description="Ready-to-use SQL migration script.",
    )


class RunRecord(BaseModel):
    """Persisted record of a single optimization pipeline run, stored in SQLite history."""

    run_id: Optional[int] = Field(
        None,
        description="Auto-assigned integer ID from the SQLite store.",
    )
    timestamp: datetime.datetime = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc),
        description="UTC timestamp when the run completed.",
    )
    query_fingerprint: str = Field(
        ...,
        description="SHA-256 hex digest of the (scrubbed) target query — used for dedup.",
    )
    query_preview: str = Field(
        ...,
        description="First 200 chars of the scrubbed query for display purposes.",
    )
    status: str = Field(
        ...,
        description="One of: success | no_improvement | no_optimization_possible | error.",
    )
    winning_ddl: Optional[str] = Field(
        None,
        description="The DDL that was applied (or proposed in dry-run mode).",
    )
    baseline_ms: Optional[float] = Field(
        None,
        description="Baseline execution time in milliseconds.",
    )
    optimized_ms: Optional[float] = Field(
        None,
        description="Optimized execution time in milliseconds.",
    )
    performance_gain_pct: Optional[float] = Field(
        None,
        description="Percentage improvement over baseline.",
    )
    migration_up_path: Optional[str] = Field(
        None,
        description="Absolute path to the generated UP migration file, if any.",
    )
    migration_down_path: Optional[str] = Field(
        None,
        description="Absolute path to the generated DOWN migration file, if any.",
    )
    applied: bool = Field(
        False,
        description="True if the DDL was actually applied to the database (not dry-run).",
    )
    llm_provider: Optional[str] = Field(
        None,
        description="The LLM provider used for this run.",
    )
    llm_model: Optional[str] = Field(
        None,
        description="The LLM model name used for this run.",
    )
