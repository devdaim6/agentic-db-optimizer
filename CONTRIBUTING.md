# Contributing to Agentic DB Optimizer

Thanks for your interest! Here's everything you need to get started.

---

## Development Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/devdaim6/agentic-db-optimizer.git
cd agentic-db-optimizer

# 2. Create the virtual environment
uv venv && source .venv/bin/activate
uv pip install -e .

# 3. Set up credentials via environment variables (never in files)
export DB_CONNECTION_URI="postgresql://user:password@localhost:5432/mydb"
export LLM_API_KEY="your-api-key"

# 4. Copy the example config
cp agent-config.example.yaml agent-config.yaml

# 5. Run the agent
uv run db-agent
```

---

## Coding Guidelines

- **Never commit secrets.** API keys and database credentials must stay in environment variables. `agent-config.yaml` is gitignored for this reason.
- **Keep security layers intact.** Do not weaken the denylist/allowlist in `security_guardrails.py` without a compelling reason and a clear comment explaining the exception.
- **Prefer explicit over clever.** This is a safety-critical tool — readability matters more than cleverness.
- **Comment agent decisions.** If you change agent prompts or tool behaviour, explain *why* in a comment, not just *what*.
- **Keep changes focused.** One logical change per PR.

---

## Pull Requests

1. Fork the repo and create a branch: `git checkout -b feat/my-feature`
2. Make your changes
3. Run a quick sanity check: `python -m py_compile src/*.py`
4. Open a PR with:
   - A clear title and description of what changed and why
   - Reproduction steps for bug fixes
   - Links to any relevant issues

---

## Testing

There are currently no automated tests. Until a test suite is added:
- Run `uv run db-agent` against a real (or local) PostgreSQL database
- Check the audit log at `~/.local/state/db-optimizer/agent_audit.log` for unexpected errors
- If you add tests, include instructions in your PR on how to run them

---

## Security Issues

Do **not** open a public issue for security vulnerabilities. See [SECURITY.md](SECURITY.md) for the responsible disclosure process.
