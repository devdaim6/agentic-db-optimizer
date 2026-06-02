<div align="center">

# 🛡️ Agentic DB Optimizer

**An autonomous, multi-agent PostgreSQL query optimizer built for safety-critical production environments.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PostgreSQL](https://img.shields.io/badge/database-PostgreSQL-336791.svg)](https://www.postgresql.org/)
[![pydantic-ai](https://img.shields.io/badge/framework-pydantic--ai-E92063.svg)](https://ai.pydantic.dev/)

</div>

---

## What Is This?

**Agentic DB Optimizer** is a CLI tool that autonomously finds and fixes slow PostgreSQL queries — without you writing a single line of SQL. It runs a **3-agent pipeline** that gathers real schema context, proposes an index or statistics optimization, tests it in a fully sandboxed transaction (always rolled back), measures actual EXPLAIN ANALYZE timings, and — if the improvement is real — exports timestamped UP/DOWN migration files and prompts you to apply it.

All DDL is gated through a **6-layer security stack** before touching your database. Your credentials never leave your machine. Your data never touches an LLM.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     db-agent  CLI Entry                         │
│           (uv run db-agent / --query / --file)                  │
└─────────────────┬───────────────────────────────────────────────┘
                  │
         L4/L5 Security Gates
         (length limit + PII masking)
                  │
    ┌─────────────▼─────────────┐
    │   Phase 1: context_agent  │  ← fetch_schema, get_baseline_plan,
    │   (Read-only DB tools)    │    get_existing_indexes, get_table_statistics
    └─────────────┬─────────────┘
                  │  QueryContext (schema + plan + indexes + stats)
    ┌─────────────▼─────────────┐
    │ Phase 2: hypothesis_agent │  ← Pure reasoning, no DB access
    │ (Pure LLM reasoning)      │    Proposes ONE DDL statement
    └─────────────┬─────────────┘
                  │  proposed_ddl
    ┌─────────────▼─────────────┐
    │ Phase 3: validation_agent │  ← L1–L4 security checks
    │ (Sandboxed DDL testing)   │    test_hypothesis tool
    │                           │    → BEGIN → DDL → EXPLAIN ANALYZE
    │                           │    → ROLLBACK (always)
    └─────────────┬─────────────┘
                  │
         perf_gain_percent > 0?
        ┌────────────────────┐
   No ──► Feed back to Phase 2   (up to 3 iterations)
        └────────────────────┘
   Yes ──► Side-by-side table + migrations/ + interactive apply
```

---

## The 6-Layer Security Model

Every DDL the LLM proposes passes through this stack **before any DB execution**:

| Layer | Name | What It Does |
|:-----:|------|--------------|
| **L1** | Input Sanitisation | Strips SQL comments and normalises whitespace — blocks `DR/**/OP` obfuscation tricks |
| **L2** | Denylist | Blocks `DROP`, `DELETE`, `UPDATE`, `TRUNCATE`, `INSERT`, `GRANT`, `REVOKE`, `ALTER TABLE`, `CREATE EXTENSION`, `VACUUM FULL`, `REINDEX`, `pg_terminate_backend`, `dblink`, and more |
| **L3** | Allowlist | DDL must begin with `CREATE INDEX`, `CREATE UNIQUE INDEX`, `CREATE STATISTICS`, `ANALYZE`, `SET LOCAL`, or `COMMENT ON` |
| **L4** | Structural Limits | DDL ≤ 2,000 chars · Query ≤ 10,000 chars · Max 8 tool calls per agent · Max 10 schema tables |
| **L5** | PII Redaction | Scrubs email addresses, UUIDs, phone numbers, IPs, and long numeric IDs from queries **before** sending to any LLM |
| **L6** | Audit Log | Every event (tool call, security block, DDL execution, migration apply) written to `~/.local/state/db-optimizer/agent_audit.log` in append-only JSON |

The sandbox transaction itself also has a **3-second DB-level statement timeout** (`SET LOCAL statement_timeout = 3000`) and is **always rolled back** via `ForceRollbackException` — there is no code path that commits.

---

## Prerequisites

- **Python 3.10+**
- **PostgreSQL** (any version with `pg_stat_statements` available)
- An LLM API key from **Groq** (free), **OpenAI**, or a local **Ollama** install

---

## Installation

```bash
# 1. Clone
git clone https://github.com/devdaim6/agentic-db-optimizer.git
cd agentic-db-optimizer

# 2. Create environment (uv recommended)
uv venv && source .venv/bin/activate
uv pip install -e .

# Or with standard pip
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

---

## Configuration

**Step 1 — Set environment variables (never put secrets in files):**

```bash
export DB_CONNECTION_URI="postgresql://user:password@host:5432/mydb?sslmode=require"
export LLM_API_KEY="gsk_..."          # Groq · or sk-... for OpenAI
```

**Step 2 — Copy the example config:**

```bash
cp agent-config.example.yaml agent-config.yaml
```

The example file already uses `$DB_CONNECTION_URI` and `$LLM_API_KEY` — no edits needed if you set the env vars above.

**To use a different provider**, edit `agent-config.yaml`:

```yaml
llm:
  provider: "groq"           # groq | openai | ollama | anthropic | mistral
  model_name: "llama-3.3-70b-versatile"
  base_url: "https://api.groq.com/openai/v1"
  api_key: "$LLM_API_KEY"
```

**To use Ollama (free, local, no API key needed):**

```yaml
llm:
  provider: "ollama"
  model_name: "deepseek-r1:8b"
  base_url: "http://localhost:11434"
```

**Optional — enable pg_stat_statements** (for auto-discovery mode):

```sql
-- In postgresql.conf:
shared_preload_libraries = 'pg_stat_statements'

-- Then in your DB:
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
```

---

## Usage

### Auto-Discovery Mode
Finds the worst query exceeding `slow_query_threshold_ms` in `pg_stat_statements` and optimizes it:

```bash
uv run db-agent
```

### Optimize a Specific Query
```bash
uv run db-agent --query "SELECT * FROM orders WHERE user_id = \$1 AND status = \$2"
```

### Load a Query from a SQL File
```bash
uv run db-agent --file path/to/slow_query.sql
```

### Custom Config Path
```bash
uv run db-agent --config-path /etc/myapp/db-optimizer.yaml
```

---

## Pipeline Output

### 1. Terminal Performance Table
```
📊 Side-by-Side Performance Comparison
┌──────────────────────┬──────────────────────┬──────────────────────┬──────────────────────┐
│ Metric               │ Baseline (Before)    │ Optimized (After)    │ Improvement          │
├──────────────────────┼──────────────────────┼──────────────────────┼──────────────────────┤
│ Execution Time       │ 421.50 ms            │ 12.10 ms             │ 🟢 97.13% faster     │
│ Planner Est. Cost    │ 45000.12             │ 120.45               │ 🟢 99.73% reduction  │
│ Access Scans         │ Seq Scan on orders   │ Index Scan on orders │ Index scan utilized  │
└──────────────────────┴──────────────────────┴──────────────────────┴──────────────────────┘
```

### 2. Strategy Explanation + Migration Script
The agent explains its reasoning and outputs the exact SQL:

```sql
-- Migration UP: Applied optimization
-- Generated by DB Optimizer Agentic Pipeline

CREATE INDEX CONCURRENTLY idx_orders_user_status ON orders (user_id, status);
```

### 3. Timestamped Migration Files
Saved next to your `agent-config.yaml` in `migrations/`:
```
migrations/
  20260601120000_optimize_up.sql
  20260601120000_optimize_down.sql   ← DROP INDEX CONCURRENTLY ...
```

### 4. Interactive Apply Prompt
```
Do you want to apply this migration to the database now? [y/N]:
```
The agent checks idempotency first — if the index already exists, it skips silently.

---

## Environment Variables Reference

| Variable | Required | Description |
|----------|----------|-------------|
| `DB_CONNECTION_URI` | ✅ Yes | Full PostgreSQL connection string |
| `LLM_API_KEY` | ✅ Yes (remote providers) | API key for Groq / OpenAI / etc. |
| `DB_OPTIMIZER_TIMEOUT` | No | Pipeline timeout in seconds (default: `600`) |
| `DB_OPTIMIZER_LOG_DIR` | No | Override audit log directory (default: `~/.local/state/db-optimizer/`) |

---

## Project Structure

```
.
├── agent-config.example.yaml   # Template config — copy to agent-config.yaml
├── pyproject.toml
└── src/
    ├── agent.py                # context_agent · hypothesis_agent · validation_agent
    ├── config.py               # YAML config loading + Pydantic validation
    ├── main.py                 # Typer CLI · pipeline orchestration · rich UI
    ├── models.py               # QueryContext · OptimizationResult Pydantic models
    ├── security_guardrails.py  # L1–L6 security gates · PII masking · audit logger
    ├── telemetry.py            # Read-only PostgreSQL introspection queries
    └── transaction_manager.py  # Sandboxed transaction executor
```

---

## Supported LLM Providers

| Provider | `provider` value | Notes |
|----------|-----------------|-------|
| Groq | `groq` | Free tier · fast · recommended for getting started |
| OpenAI | `openai` | GPT-4o / GPT-4o-mini |
| Ollama | `ollama` | Local · free · no data leaves your machine |
| Anthropic | `anthropic` | Claude models |
| Mistral | `mistral` | Mistral models |

---

## Security

- **No data sent to LLMs** — only query structure (with literals redacted by L5)
- **No DDL ever committed** — sandbox always rolls back
- **Credentials** read from environment variables only — never from code
- **Audit trail** at `~/.local/state/db-optimizer/agent_audit.log`

To report a vulnerability, see [SECURITY.md](SECURITY.md).

---

## License

[MIT](LICENSE)
