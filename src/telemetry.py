"""
telemetry.py
============
Read-only PostgreSQL introspection utilities used by the context_agent.

Security Controls
─────────────────
• All queries are tagged with /* db-agent-internal */ for filtering in pg_stat_statements.
• Schema introspection is scoped to the configured schema (default: 'public').
• ALL columns of matched tables are returned to avoid hypothesis-agent receiving
  an incomplete schema due to column-name extraction heuristics (Bug #1 fix).
• Table cap (MAX_SCHEMA_TABLES) is applied to prevent broad schema exposure.
• No row data is ever fetched — only structural metadata.
"""

import re
import asyncpg
import logging
import json
from typing import Optional, Dict, Any, List
from src.security_guardrails import MAX_SCHEMA_TABLES

logger = logging.getLogger(__name__)


async def get_db_connection(uri: str) -> asyncpg.Connection:
    return await asyncpg.connect(uri)


def replace_parameters(query: str) -> str:
    """
    Robust substitution utility that detects placeholders (e.g. $1, $2, $1::uuid)
    and replaces them with safe dummy values to allow EXPLAIN ANALYZE to execute.
    Handles array types, OID casts, JSONB/JSON, interval, network types, and
    common pg_catalog parameter patterns.

    Order is critical — array types and more specific casts MUST precede scalar fallbacks.
    """
    # ── Array types (must come before scalar types) ────────────────────────
    query = re.sub(r'\$\d+::oid\[\]', "ARRAY[1]::oid[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::int(?:eger)?\[\]', "ARRAY[1]::int[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::bigint\[\]', "ARRAY[1]::bigint[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::text\[\]', "ARRAY['1']::text[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::varchar\[\]', "ARRAY['1']::varchar[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::uuid\[\]', "ARRAY['00000000-0000-0000-0000-000000000000']::uuid[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::jsonb?\[\]', "ARRAY['{}']::jsonb[]", query, flags=re.IGNORECASE)

    # ── Scalar typed casts ─────────────────────────────────────────────────
    query = re.sub(r'\$\d+::uuid', "'00000000-0000-0000-0000-000000000000'::uuid", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::timestamp(?:tz)?', "NOW()", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::date', "CURRENT_DATE", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::time(?:tz)?', "CURRENT_TIME", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::interval', "'1 day'::interval", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::oid', "1::oid", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::regtype', "1::regtype", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::regclass', "1::regclass", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::name', "'public'::name", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::bigint', "1", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::int(?:eger)?', "1", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::smallint', "1", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::float(?:8)?', "1.0", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::double\s+precision', "1.0", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::numeric(?:\(\d+,\d+\))?', "1.0", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::decimal(?:\(\d+,\d+\))?', "1.0", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::boolean', "true", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::varchar(?:\(\d+\))?', "'1'", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::text', "'1'", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::char(?:\(\d+\))?', "'1'", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::bpchar(?:\(\d+\))?', "'1'", query, flags=re.IGNORECASE)
    # JSONB / JSON — use an empty object literal
    query = re.sub(r'\$\d+::jsonb', "'{}'::jsonb", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::json', "'{}'::json", query, flags=re.IGNORECASE)
    # Network / address types
    query = re.sub(r'\$\d+::inet', "'127.0.0.1'::inet", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::cidr', "'127.0.0.0/8'::cidr", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::macaddr', "'00:00:00:00:00:00'::macaddr", query, flags=re.IGNORECASE)
    # Range types
    query = re.sub(r'\$\d+::(?:ts|tstz)range', "'[2000-01-01,2000-01-02)'", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::(?:int4|int8|num)range', "'[1,10)'", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::daterange', "'[2000-01-01,2000-01-02)'", query, flags=re.IGNORECASE)
    # Byte / bit types
    query = re.sub(r'\$\d+::bytea', "''::bytea", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::bit(?:\(\d+\))?', "B'0'", query, flags=re.IGNORECASE)
    # User-defined / enum / composite — safe NULL fallback
    query = re.sub(r'\$\d+::\w+', "NULL", query, flags=re.IGNORECASE)

    # ── Fallback: any remaining untyped $N ─────────────────────────────────
    query = re.sub(r'\$\d+', "'1'", query)
    return query


def extract_tables_from_query(query: str) -> List[str]:
    """
    JIT Targeted Schema Ingestion: Extracts potential table names from FROM and JOIN clauses.
    Handles schema-qualified names (schema.table) by extracting the table part only.
    """
    query_upper = query.upper()
    tables = set()

    matches = re.finditer(r'\b(?:FROM|JOIN)\s+([a-zA-Z0-9_.]+)', query_upper)
    for match in matches:
        table_name = match.group(1).lower()
        if '.' in table_name:
            table_name = table_name.split('.')[-1]
        tables.add(table_name)

    return list(tables)


async def check_pg_stat_statements(conn: asyncpg.Connection) -> bool:
    """
    Returns True if pg_stat_statements is installed and accessible, False otherwise.
    Used to provide a friendly setup guide instead of a blank 'no slow queries found' message.
    """
    try:
        result = await conn.fetchval(
            "/* db-agent-internal */ "
            "SELECT COUNT(*) FROM pg_extension WHERE extname = 'pg_stat_statements'"
        )
        return int(result or 0) > 0
    except Exception:
        return False


async def fetch_jit_schema(conn: asyncpg.Connection, query: str, schema: str = "public") -> str:
    """
    Fetches DDL definitions for ALL columns of tables referenced in the query.

    Bug Fix: Previously filtered to only columns explicitly named in the query text,
    which caused the hypothesis agent to receive an incomplete schema when columns
    were aliased, used in JOINs, or referenced indirectly. Now returns ALL columns
    of matched tables so the agent always has the full picture.

    Security Controls:
    • Limited to the configured schema — no cross-schema leakage.
    • Capped at MAX_SCHEMA_TABLES tables per run to prevent broad exposure.
    • Fetches only column names and types — no row data, no default values.
    """
    tables = extract_tables_from_query(query)
    if not tables:
        return "No explicit tables detected in query."

    # Cap the number of tables to prevent over-exposure of the schema
    if len(tables) > MAX_SCHEMA_TABLES:
        tables = tables[:MAX_SCHEMA_TABLES]

    schema_query = """
        /* db-agent-internal */
        SELECT table_name, column_name, data_type, is_nullable, column_default IS NOT NULL AS has_default
        FROM information_schema.columns
        WHERE table_schema = $1 AND table_name = ANY($2)
        ORDER BY table_name, ordinal_position;
    """
    rows = await conn.fetch(schema_query, schema, tables)

    if not rows:
        return f"No schema found in '{schema}' schema for tables: {', '.join(tables)}"

    schemas: dict[str, list[str]] = {}
    for row in rows:
        t_name = row['table_name']
        c_name = row['column_name']
        d_type = row['data_type']
        nullable = "NULL" if row['is_nullable'] == 'YES' else "NOT NULL"
        default_marker = " DEFAULT" if row['has_default'] else ""
        col_desc = f"{c_name} {d_type} {nullable}{default_marker}"
        schemas.setdefault(t_name, []).append(col_desc)

    output = []
    for t_name, cols in schemas.items():
        output.append(f"Table: {t_name} (schema: {schema})")
        for col in cols:
            output.append(f"  - {col}")

    return "\n".join(output)


def condense_explain_plan(plan_node: Dict[str, Any]) -> Dict[str, Any]:
    """
    Radical JSON Tree Condensation: Recursively walk the EXPLAIN plan tree
    and drop non-essential keys, keeping only those critical for bottleneck diagnosis.
    """
    keys_to_keep = {
        'Node Type', 'Relation Name', 'Alias', 'Total Cost',
        'Actual Rows', 'Actual Loops', 'Filter', 'Index Name',
        'Index Cond', 'Recheck Cond', 'Group Key', 'Sort Key',
        'Join Type', 'Hash Cond', 'Merge Cond',
    }

    condensed = {}
    for key, value in plan_node.items():
        if key in keys_to_keep:
            condensed[key] = value
        elif key == 'Plans' and isinstance(value, list):
            condensed['Plans'] = [condense_explain_plan(sub_plan) for sub_plan in value]

    return condensed


def apply_dynamic_token_budget_guardrail(
    schema_text: str, plan_json: dict, model_context_limit: int = 8000
) -> dict:
    """
    Dynamic Token Budget Guardrail:
    Tracks telemetry data payload size. If combined schema and plan exceed 50% of the target context,
    it strips comments, type syntax, and further condenses the payload.
    """
    schema_tokens_approx = len(schema_text) // 4
    plan_tokens_approx = len(json.dumps(plan_json)) // 4

    budget_used = schema_tokens_approx + plan_tokens_approx

    if budget_used > (model_context_limit * 0.5):
        # Strip data types from schema (e.g., "- id integer NOT NULL" -> "- id")
        stripped_schema = re.sub(r'(\s+-\s+\w+)\s+.*', r'\1', schema_text)

        return {
            "schema": stripped_schema,
            "plan": plan_json,
            "warning": "Context severely condensed due to token budget constraints.",
        }

    return {
        "schema": schema_text,
        "plan": plan_json,
    }


# Exclusion patterns for queries that cannot be meaningfully optimised with user-level DDL.
# Rules:
#   1. Only exclude standard PostgreSQL system internals — no cloud/app-specific strings.
#   2. Never exclude based on application table names (e.g. "migration", "health_check")
#      because those are legitimate user tables on many deployments.
#   3. Use the narrowest possible prefix to avoid accidental false-positives.
_SYSTEM_QUERY_PATTERNS = [
    # ── Our own internal queries (tagged with comment marker) ──────────────
    'db-agent-internal',

    # ── asyncpg driver-internal queries ────────────────────────────────────
    'typeinfo_tree',            # Type resolution CTE sent on every connection

    # ── Standard PostgreSQL system catalog (pg_catalog.*) ──────────────────
    # A single prefix covers pg_type, pg_namespace, pg_class, pg_database, etc.
    'pg_catalog.',

    # ── PostgreSQL information schema ──────────────────────────────────────
    'information_schema.',

    # ── PostgreSQL built-in statistics / monitoring views ─────────────────
    # These are diagnostic views, not user tables.
    'pg_stat_statements',
    'pg_stat_user_tables',
    'pg_stat_user_indexes',
    'pg_statio_',
    'pg_stat_activity',
    'pg_stat_bgwriter',
]


async def fetch_slowest_queries(
    conn: asyncpg.Connection,
    threshold_ms: int,
    limit: int = 1,
) -> List[Dict[str, Any]]:
    """
    Logarithmic Telemetry Paging: Fetches the top `limit` slowest actionable queries.

    Filters applied:
    • Only SELECT / WITH (CTE) queries — actionable index optimization targets.
    • Excludes asyncpg driver-internal queries (typeinfo_tree, pg_catalog.*)
      which only reference system catalogs and cannot be optimized by user DDL.
    • Excludes monitoring/system queries (pg_stat_statements, health_check, etc.)
    • Applies all filters server-side via SQL WHERE to minimize data transfer.
    """
    try:
        exclusion_clauses = "\n".join(
            f"              AND query NOT ILIKE '%{pat}%'"
            for pat in _SYSTEM_QUERY_PATTERNS
        )
        sql = f"""
            SELECT
                query,
                calls,
                total_exec_time,
                (total_exec_time / calls) AS mean_time_ms
            FROM pg_stat_statements
            WHERE (total_exec_time / calls) > $1
              -- Only actionable query types for index optimization
              AND (
                  TRIM(query) ILIKE 'SELECT %'
                  OR TRIM(query) ILIKE 'WITH %'
              )
              -- Exclude BEGIN / EXPLAIN overhead
              AND query NOT ILIKE '%BEGIN%'
              AND query NOT ILIKE '%EXPLAIN%'
{exclusion_clauses}
            ORDER BY mean_time_ms DESC
            LIMIT $2;
        """
        rows = await conn.fetch(sql, threshold_ms, limit)
        return [dict(r) for r in rows]
    except asyncpg.exceptions.UndefinedTableError:
        logger.warning("pg_stat_statements not installed or not accessible.")
        return []


async def fetch_slowest_query(
    conn: asyncpg.Connection, threshold_ms: int
) -> Optional[Dict[str, Any]]:
    """
    Backwards-compatible single-query wrapper around fetch_slowest_queries.
    """
    results = await fetch_slowest_queries(conn, threshold_ms, limit=1)
    return results[0] if results else None


async def fetch_existing_indexes(
    conn: asyncpg.Connection, query: str, schema: str = "public"
) -> str:
    """
    [READ-ONLY] Fetches all existing index definitions for tables referenced in the query.
    Uses the system pg_indexes view.
    """
    tables = extract_tables_from_query(query)
    if not tables:
        return "No tables detected."

    # Cap the number of tables to prevent over-exposure
    if len(tables) > MAX_SCHEMA_TABLES:
        tables = tables[:MAX_SCHEMA_TABLES]

    indexes_query = """
        /* db-agent-internal */
        SELECT tablename, indexname, indexdef
        FROM pg_indexes
        WHERE schemaname = $1 AND tablename = ANY($2)
        ORDER BY tablename, indexname;
    """
    rows = await conn.fetch(indexes_query, schema, tables)
    if not rows:
        return f"No existing indexes found in '{schema}' schema for tables: {', '.join(tables)}"

    output = []
    current_table = None
    for row in rows:
        tbl = row['tablename']
        if tbl != current_table:
            output.append(f"Table: {tbl}")
            current_table = tbl
        output.append(f"  - {row['indexname']}: {row['indexdef']}")

    return "\n".join(output)


async def fetch_table_statistics(
    conn: asyncpg.Connection, query: str, schema: str = "public"
) -> str:
    """
    [READ-ONLY] Fetches table size, estimated row count, live/dead tuple ratios,
    and last autovacuum/autoanalyze timestamps for tables referenced in the query.
    Uses system catalogs pg_class, pg_namespace, and pg_stat_user_tables.
    """
    tables = extract_tables_from_query(query)
    if not tables:
        return "No tables detected."

    # Cap the number of tables to prevent over-exposure
    if len(tables) > MAX_SCHEMA_TABLES:
        tables = tables[:MAX_SCHEMA_TABLES]

    stats_query = """
        /* db-agent-internal */
        SELECT
            c.relname                                          AS table_name,
            c.reltuples                                        AS estimated_rows,
            pg_size_pretty(pg_total_relation_size(c.oid))     AS total_size,
            pg_size_pretty(pg_relation_size(c.oid))           AS table_size,
            pg_size_pretty(
                pg_total_relation_size(c.oid)
                - pg_relation_size(c.oid)
            )                                                  AS index_size,
            COALESCE(s.n_live_tup, 0)                         AS live_tuples,
            COALESCE(s.n_dead_tup, 0)                         AS dead_tuples,
            s.last_autoanalyze,
            s.last_autovacuum
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        LEFT JOIN pg_stat_user_tables s
            ON s.relname = c.relname AND s.schemaname = n.nspname
        WHERE n.nspname = $1 AND c.relname = ANY($2) AND c.relkind = 'r'
        ORDER BY c.relname;
    """
    rows = await conn.fetch(stats_query, schema, tables)
    if not rows:
        return f"No statistics found in '{schema}' schema for tables: {', '.join(tables)}"

    output = []
    for row in rows:
        last_analyze = str(row['last_autoanalyze'])[:19] if row['last_autoanalyze'] else "never"
        last_vacuum = str(row['last_autovacuum'])[:19] if row['last_autovacuum'] else "never"
        output.append(
            f"Table: {row['table_name']}\n"
            f"  - Estimated Rows : {int(row['estimated_rows']):,}\n"
            f"  - Live Tuples    : {int(row['live_tuples']):,}\n"
            f"  - Dead Tuples    : {int(row['dead_tuples']):,}\n"
            f"  - Table Size     : {row['table_size']}\n"
            f"  - Index Size     : {row['index_size']}\n"
            f"  - Total Size     : {row['total_size']}\n"
            f"  - Last Autoanalyze: {last_analyze}\n"
            f"  - Last Autovacuum : {last_vacuum}"
        )
    return "\n\n".join(output)


async def fetch_column_statistics(
    conn: asyncpg.Connection, table: str, column: str, schema: str = "public"
) -> str:
    """
    [READ-ONLY] Fetches distinct counts (cardinality) and null fractions for a specific column.
    Useful for determining if a column is a good index candidate.
    """
    stats_query = """
        /* db-agent-internal */
        SELECT 
            n_distinct,
            null_frac,
            correlation
        FROM pg_stats
        WHERE schemaname = $1 AND tablename = $2 AND attname = $3;
    """
    row = await conn.fetchrow(stats_query, schema, table, column)
    if not row:
        return f"No statistics found for column '{column}' in table '{schema}.{table}' (has it been analyzed?)"
    
    n_distinct = row['n_distinct']
    null_frac = row['null_frac']
    correlation = row['correlation']
    
    dist_str = f"{n_distinct}" if n_distinct >= 0 else f"{abs(n_distinct * 100):.1f}% of total rows"
    corr_str = f"{correlation:.3f}" if correlation is not None else "Unknown"
    
    return (
        f"Column: {schema}.{table}.{column}\n"
        f"  - Distinct Values: {dist_str}\n"
        f"  - Null Fraction  : {null_frac * 100:.2f}%\n"
        f"  - Correlation    : {corr_str}"
    )


async def fetch_all_index_stats(conn: asyncpg.Connection, schema: str = "public") -> str:
    """
    [READ-ONLY] Fetches all indexes in the schema along with their usage statistics (idx_scan).
    Useful for identifying unused or redundant indexes for cleanup.
    """
    stats_query = """
        /* db-agent-internal */
        SELECT 
            i.relname AS table_name, 
            i.indexrelname AS index_name, 
            i.idx_scan, 
            pg_size_pretty(pg_relation_size(i.indexrelid)) AS index_size,
            idx.indisunique,
            idx.indisprimary,
            pg_get_indexdef(i.indexrelid) AS index_def
        FROM pg_stat_user_indexes i
        JOIN pg_index idx ON i.indexrelid = idx.indexrelid
        WHERE i.schemaname = $1
        ORDER BY i.relname, i.indexrelname;
    """
    rows = await conn.fetch(stats_query, schema)
    if not rows:
        return f"No user indexes found in schema '{schema}'."
    
    output = []
    for row in rows:
        tags = []
        if row['indisprimary']: tags.append("PRIMARY KEY")
        if row['indisunique']: tags.append("UNIQUE")
        tag_str = f" [{', '.join(tags)}]" if tags else ""
        
        output.append(
            f"Table: {row['table_name']} | Index: {row['index_name']}{tag_str}\n"
            f"  - Scans: {row['idx_scan']}\n"
            f"  - Size : {row['index_size']}\n"
            f"  - Def  : {row['index_def']}"
        )
    return "\n\n".join(output)
