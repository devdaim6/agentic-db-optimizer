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
    Handles array types, OID casts, and common pg_catalog parameter patterns.
    """
    # ── Array types (must come before scalar types) ────────────────────────
    query = re.sub(r'\$\d+::oid\[\]', "ARRAY[1]::oid[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::int(?:eger)?\[\]', "ARRAY[1]::int[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::bigint\[\]', "ARRAY[1]::bigint[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::text\[\]', "ARRAY['1']::text[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::varchar\[\]', "ARRAY['1']::varchar[]", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::uuid\[\]', "ARRAY['00000000-0000-0000-0000-000000000000']::uuid[]", query, flags=re.IGNORECASE)

    # ── Scalar typed casts ─────────────────────────────────────────────────
    query = re.sub(r'\$\d+::uuid', "'00000000-0000-0000-0000-000000000000'::uuid", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::timestamp(?:tz)?', "NOW()", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::date', "CURRENT_DATE", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::oid', "1::oid", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::regtype', "1::regtype", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::name', "'public'::name", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::bigint', "1", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::int(?:eger)?', "1", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::float(?:8)?', "1.0", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::numeric', "1.0", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::boolean', "true", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::varchar(?:\(\d+\))?', "'1'", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::text', "'1'", query, flags=re.IGNORECASE)
    query = re.sub(r'\$\d+::char(?:\(\d+\))?', "'1'", query, flags=re.IGNORECASE)

    # ── Fallback: any remaining untyped $N ─────────────────────────────────
    query = re.sub(r'\$\d+', "'1'", query)
    return query

def extract_tables_from_query(query: str) -> List[str]:
    """
    JIT Targeted Schema Ingestion: Extracts potential table names from FROM and JOIN clauses.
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

def extract_columns_from_query(query: str) -> List[str]:
    """
    Extracts potential column names from the query to filter schema results.
    """
    tokens = re.findall(r'\b[a-zA-Z_][a-zA-Z0-9_]*\b', query.lower())
    return list(set(tokens))

async def fetch_jit_schema(conn: asyncpg.Connection, query: str) -> str:
    """
    Fetches DDL definitions EXCLUSIVELY for tables referenced in the query.
    
    Security Controls:
    • Limited to the 'public' schema only — no cross-schema leakage.
    • Capped at MAX_SCHEMA_TABLES tables per run to prevent broad exposure.
    • Fetches only column names and types — no row data, no default values.
    • Columns are further filtered to only those referenced in the query text.
    """
    tables = extract_tables_from_query(query)
    if not tables:
        return "No explicit tables detected in query."

    # Cap the number of tables to prevent over-exposure of the schema
    if len(tables) > MAX_SCHEMA_TABLES:
        tables = tables[:MAX_SCHEMA_TABLES]

    referenced_columns = extract_columns_from_query(query)

    schema_query = """
        /* db-agent-internal */
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = ANY($1)
        ORDER BY table_name, ordinal_position;
    """
    rows = await conn.fetch(schema_query, tables)
    
    if not rows:
        return f"No schema found in public schema for tables: {', '.join(tables)}"
        
    schemas = {}
    for row in rows:
        t_name = row['table_name']
        c_name = row['column_name']
        d_type = row['data_type']
        
        if c_name.lower() in referenced_columns:
            if t_name not in schemas:
                schemas[t_name] = []
            schemas[t_name].append(f"{c_name} {d_type}")
        
    output = []
    for t_name, cols in schemas.items():
        output.append(f"Table: {t_name}")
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
        'Actual Rows', 'Filter', 'Index Name', 'Group Key'
    }
    
    condensed = {}
    for key, value in plan_node.items():
        if key in keys_to_keep:
            condensed[key] = value
        elif key == 'Plans' and isinstance(value, list):
            condensed['Plans'] = [condense_explain_plan(sub_plan) for sub_plan in value]
            
    return condensed

def apply_dynamic_token_budget_guardrail(schema_text: str, plan_json: dict, model_context_limit: int = 8000) -> dict:
    """
    Dynamic Token Budget Guardrail:
    Tracks telemetry data payload size. If combined schema and plan exceed 50% of the target context,
    it strips comments, type syntax, and further condenses the payload.
    """
    schema_tokens_approx = len(schema_text) // 4
    plan_tokens_approx = len(json.dumps(plan_json)) // 4
    
    budget_used = schema_tokens_approx + plan_tokens_approx
    
    if budget_used > (model_context_limit * 0.5):
        # Strip data types from schema (e.g., "- id integer" -> "- id")
        stripped_schema = re.sub(r'(\s+-\s+\w+)\s+\w+.*', r'\1', schema_text)
        
        return {
            "schema": stripped_schema,
            "plan": plan_json,
            "warning": "Context severely condensed due to token budget constraints."
        }
    
    return {
        "schema": schema_text,
        "plan": plan_json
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



async def fetch_slowest_query(conn: asyncpg.Connection, threshold_ms: int) -> Optional[Dict[str, Any]]:
    """
    Logarithmic Telemetry Paging: Fetches the single slowest actionable query.

    Filters applied:
    • Only SELECT / WITH (CTE) queries — actionable index optimization targets.
    • Excludes asyncpg driver-internal queries (typeinfo_tree, pg_catalog.*)
      which only reference system catalogs and cannot be optimized by user DDL.
    • Excludes monitoring/system queries (pg_stat_statements, health_check, etc.)
    • Applies all filters server-side via SQL WHERE to minimize data transfer.
    """
    try:
        # Build server-side exclusion clauses for known unoptimizable patterns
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
            LIMIT 1;
        """
        result = await conn.fetchrow(sql, threshold_ms)
        if result:
            return dict(result)
        return None
    except asyncpg.exceptions.UndefinedTableError:
        logger.warning("pg_stat_statements not installed or not accessible.")
        return None



async def fetch_existing_indexes(conn: asyncpg.Connection, query: str) -> str:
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
        WHERE schemaname = 'public' AND tablename = ANY($1)
        ORDER BY tablename, indexname;
    """
    rows = await conn.fetch(indexes_query, tables)
    if not rows:
        return f"No existing indexes found in public schema for tables: {', '.join(tables)}"
    
    output = []
    current_table = None
    for row in rows:
        tbl = row['tablename']
        if tbl != current_table:
            output.append(f"Table: {tbl}")
            current_table = tbl
        output.append(f"  - {row['indexname']}: {row['indexdef']}")
    
    return "\n".join(output)


async def fetch_table_statistics(conn: asyncpg.Connection, query: str) -> str:
    """
    [READ-ONLY] Fetches table size and estimated row count for tables referenced in the query.
    Uses system catalogs pg_class and pg_namespace.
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
            c.relname AS table_name,
            c.reltuples AS estimated_rows,
            pg_size_pretty(pg_total_relation_size(c.oid)) AS total_size
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relname = ANY($1) AND c.relkind = 'r'
        ORDER BY c.relname;
    """
    rows = await conn.fetch(stats_query, tables)
    if not rows:
        return f"No statistics found in public schema for tables: {', '.join(tables)}"
    
    output = []
    for row in rows:
        output.append(
            f"Table: {row['table_name']}\n"
            f"  - Estimated Rows: {int(row['estimated_rows']):,}\n"
            f"  - Total Disk Size: {row['total_size']}"
        )
    return "\n".join(output)

