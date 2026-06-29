<div align="center">

# 🛡️ Agentic DB Optimizer

**An autonomous, loop-engineering PostgreSQL optimizer built for safety-critical production environments.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PostgreSQL](https://img.shields.io/badge/database-PostgreSQL-336791.svg)](https://www.postgresql.org/)
[![pydantic-ai](https://img.shields.io/badge/framework-pydantic--ai-E92063.svg)](https://ai.pydantic.dev/)

</div>

---

## What Is This?

**Agentic DB Optimizer** is a CLI tool that autonomously finds and fixes slow PostgreSQL queries — without you writing a single line of SQL. It runs a **ReAct loop-engineering pipeline** that gathers real schema context, proposes an index or statistics optimization, tests it in a fully sandboxed transaction (always rolled back), measures actual EXPLAIN ANALYZE timings, and — if the improvement is real — exports timestamped UP/DOWN migration files and prompts you to apply it.

All DDL is gated through a **6-layer security stack** before touching your database. Your credentials never leave your machine. Your data never touches an LLM.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     db-agent  CLI Entry                         │
│    (optimize / cleanup / history / show-audit)                  │
└─────────────────┬───────────────────────────────────────────────┘
                  │
         L4/L5 Security Gates
         (length limit + PII masking)
                  │
    ┌─────────────▼─────────────┐
    │  ReAct Agent Loop         │  ← Tools: fetch_schema, get_baseline_plan,
    │  (optimizer or cleanup)   │           test_hypothesis, get_column_stats,
    └─────────────┬─────────────┘           get_all_index_stats
                  │
        (Agent streams reasoning to CLI)
                  │
         perf_gain_percent > 0?
        ┌────────────────────┐
   No ──► Refine Hypothesis  │ (up to 20 tool calls)
        └────────────────────┘
   Yes ──► Side-by-side Visual Trees + interactive apply
```

---

## The 6-Layer Security Model

Every DDL the LLM proposes passes through this stack **before any DB execution**:

| Layer | Name | What It Does |
|:-----:|------|--------------|
| **L1** | Input Sanitisation | Strips SQL comments and normalises whitespace — blocks `DR/**/OP` obfuscation tricks |
| **L2** | Denylist | Blocks `DROP TABLE`, `DELETE`, `UPDATE`, `TRUNCATE`, `INSERT`, `GRANT`, `REVOKE`, `ALTER TABLE` and more |
| **L3** | Allowlist | DDL must begin with `CREATE INDEX`, `DROP INDEX CONCURRENTLY`, `ANALYZE`, `SET LOCAL`, or `COMMENT ON` |
| **L4** | Structural Limits | DDL ≤ 2,000 chars · Query ≤ 10,000 chars · Max 20 tool calls per agent |
| **L5** | PII Redaction | Scrubs email addresses, UUIDs, phone numbers, IPs, and long numeric IDs from queries **before** sending to any LLM |
| **L6** | Audit Log | Every event (tool call, security block, DDL execution, migration apply) written to `~/.local/state/db-optimizer/agent_audit.log` |

The sandbox transaction itself also has a **3-second DB-level statement timeout** (`SET LOCAL statement_timeout = 3000`) and is **always rolled back** via `ForceRollbackException` — there is no code path that commits during testing.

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

The agent will automatically use standard PostgreSQL variables if present:
```bash
export PGHOST="localhost"
export PGPORT="5432"
export PGUSER="postgres"
export PGPASSWORD="password"
export PGDATABASE="mydb"

export LLM_API_KEY="gsk_..."          # Groq · or sk-... for OpenAI
```

**Step 2 — Copy the example config:**

```bash
cp agent-config.example.yaml agent-config.yaml
```

The example file already uses `$DB_CONNECTION_URI` and `$LLM_API_KEY` — no edits needed if you set the env vars above.

**To use Ollama (free, local, no API key needed):**

```yaml
llm:
  provider: "ollama"
  model_name: "deepseek-r1:8b"
  base_url: "http://localhost:11434"
```

---

## Usage

The CLI features a **Real-Time Agentic Interface**. When running commands, you will see the agent's internal thought process and tool calls stream live to your terminal!

### 1. Optimize Slow Queries
Finds the worst query exceeding `slow_query_threshold_ms` in `pg_stat_statements` and optimizes it:
```bash
uv run db-agent optimize
```

Specific query string:
```bash
uv run db-agent optimize --query "SELECT * FROM orders WHERE user_id = \$1 AND status = \$2"
```

### 2. Cleanup Unused Indexes (Bloat Reduction)
Autonomously finds unused or redundant indexes and proposes safe `DROP INDEX CONCURRENTLY` migrations:
```bash
uv run db-agent cleanup
```

### 3. View Analytics History
View a beautiful dashboard of all your past optimizations and cleanups:
```bash
uv run db-agent history
```

---

## Pipeline Output

### 1. Visual EXPLAIN Plans
The tool parses PostgreSQL's raw EXPLAIN JSON and renders colorful, side-by-side ASCII trees in your terminal, making it easy to see the planner's transition from a `Seq Scan` to an `Index Scan`.

### 2. Interactive Apply Prompt
The agent checks idempotency first, shows you the DDL, and asks for confirmation:
```
Do you want to apply this migration to the database now? [y/N]:
```
*Zero changes are made unless you type yes!*

### 3. Timestamped Migration Files
Saved next to your `agent-config.yaml` in `migrations/`:
```
migrations/
  20260601120000_optimize_up.sql
  20260601120000_optimize_down.sql   ← DROP INDEX CONCURRENTLY ...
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
- **No DDL ever committed during evaluation** — sandbox always rolls back
- **Credentials** read from environment variables only — never from code
- **Audit trail** at `~/.local/state/db-optimizer/agent_audit.log`

To report a vulnerability, see [SECURITY.md](SECURITY.md).

---

## License

[MIT](LICENSE)
