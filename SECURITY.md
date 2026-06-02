# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| `main` branch | ✅ Active |

## Reporting a Vulnerability

**Please do not open a public GitHub Issue for security vulnerabilities.**

Report security issues via **GitHub Security Advisories** (the "Security" tab → "Report a vulnerability"). This keeps the disclosure private until a fix is released.

If Security Advisories are not enabled on the repo, email the maintainer directly with:
- A clear description of the vulnerability
- Steps to reproduce
- Potential impact

We aim to acknowledge reports within 48 hours and release a fix within 14 days for critical issues.

---

## Security Model

This tool is designed to be safe by default against a compromised or hallucinating LLM:

### What Can the Agent Do to Your Database?
**Nothing permanent.** Every DDL the LLM proposes:
1. Is checked against a **denylist** (DROP, DELETE, UPDATE, INSERT, ALTER TABLE, CREATE EXTENSION, VACUUM FULL, pg_terminate_backend, dblink, and more)
2. Is checked against an **allowlist** (only CREATE INDEX, CREATE STATISTICS, ANALYZE)
3. Runs inside a **BEGIN … ROLLBACK** transaction that is **always rolled back** via `ForceRollbackException` — there is no commit path
4. Has a **3-second DB statement timeout** (`SET LOCAL statement_timeout = 3000`) to prevent runaway queries
5. Only executes permanently if **you explicitly type `y`** at the interactive prompt — and even then, an idempotency check runs first

### Credential Handling
- Connection URI and API keys are **only read from environment variables**
- `agent-config.yaml` uses `$DB_CONNECTION_URI` / `$LLM_API_KEY` variable references — never literal values
- The `agent-config.yaml` file is in `.gitignore` and should **never be committed**

### Data Sent to LLMs
- **Query structure only** — literals (email addresses, UUIDs, phone numbers, IPs, long IDs) are scrubbed by L5 before any text reaches an LLM
- **Schema metadata** (table names, column names, index definitions) — same as what any developer can see in `psql`
- **No row data** is ever sent to an LLM

### Audit Trail
Every tool call, security block, DDL execution, and migration apply is written to:
```
~/.local/state/db-optimizer/agent_audit.log
```
This file is append-only JSON and can be used for incident investigation.
