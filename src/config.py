"""
config.py
=========
Loads and validates the agent configuration.

Security Controls
─────────────────
• Connection URI is validated to only allow postgresql:// or postgresql+asyncpg:// schemes.
• Passwords are NEVER logged or printed — use mask_connection_uri() from security_guardrails.
• API keys are read from the YAML config or environment variables only — never hardcoded.
• Slow query threshold is bounded (min 1ms, max 60 000ms) to prevent trivially broad queries.
• Model context limit is bounded to prevent token-budget guardrail bypass.
• Schema name is validated against a safe identifier pattern to prevent injection.
"""

import os
import re
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class DBConfig(BaseModel):
    connection_uri: str = "postgresql://postgres:postgres@localhost:5432/my_dev_db"
    slow_query_threshold_ms: int = 200
    # Schema to introspect — most apps use "public" but many production systems use custom schemas.
    # Set to your app schema (e.g. "app", "tenant_001") if you use a non-public namespace.
    db_schema: str = "public"

    @field_validator("connection_uri", mode="before")
    @classmethod
    def resolve_and_validate_uri(cls, v: str) -> str:
        """Resolve $ENV_VAR references then validate the URI scheme."""
        if isinstance(v, str) and v.startswith("$"):
            env_var = v[1:] if v != "$ENV" else "DB_CONNECTION_URI"
            resolved = os.environ.get(env_var) or os.environ.get("DB_CONNECTION_URI")
            if not resolved:
                raise ValueError(
                    f"connection_uri references ${env_var} but that environment variable "
                    f"is not set. Run: export {env_var}=\"postgresql://...\""
                )
            v = resolved

        # Fallback to standard Postgres environment variables if standard default is used
        if v == "postgresql://postgres:postgres@localhost:5432/my_dev_db":
            pghost = os.environ.get("PGHOST")
            pgport = os.environ.get("PGPORT", "5432")
            pguser = os.environ.get("PGUSER", "postgres")
            pgpassword = os.environ.get("PGPASSWORD", "")
            pgdatabase = os.environ.get("PGDATABASE", "postgres")
            if pghost or os.environ.get("PGDATABASE"):
                auth = f"{pguser}:{pgpassword}@" if pgpassword else f"{pguser}@"
                v = f"postgresql://{auth}{pghost or 'localhost'}:{pgport}/{pgdatabase}"

        allowed_schemes = ("postgresql://", "postgresql+asyncpg://", "postgres://")
        if not any(v.startswith(s) for s in allowed_schemes):
            raise ValueError(
                f"connection_uri must start with one of: {allowed_schemes}. "
                "Got an unrecognised scheme — refusing to connect."
            )
        return v

    @field_validator("slow_query_threshold_ms")
    @classmethod
    def validate_threshold(cls, v: int) -> int:
        """Clamp threshold between 1ms and 60 000ms (1 minute) to prevent abuse."""
        if v < 1:
            raise ValueError("slow_query_threshold_ms must be at least 1ms.")
        if v > 60_000:
            raise ValueError("slow_query_threshold_ms must not exceed 60 000ms (1 minute).")
        return v

    @field_validator("db_schema")
    @classmethod
    def validate_schema_name(cls, v: str) -> str:
        """Validate schema is a safe SQL identifier — prevents injection via config."""
        v = v.strip()
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_$]*$', v):
            raise ValueError(
                f"schema '{v}' is not a valid PostgreSQL identifier. "
                "Use only letters, digits, underscores, and dollar signs."
            )
        if len(v) > 63:
            raise ValueError(f"schema name '{v}' exceeds PostgreSQL's 63-character limit.")
        return v


class LLMConfig(BaseModel):
    provider: str = "ollama"
    model_name: str = "deepseek-r1:8b"
    base_url: str = "http://localhost:11434"
    api_key: str | None = None
    # Token budget cap — prevents guardrail bypass by setting an absurdly large value
    model_context_limit: int = Field(default=8000, ge=1000, le=128_000)

    @field_validator("api_key", mode="before")
    @classmethod
    def resolve_api_key_from_env(cls, v: str | None) -> str | None:
        """
        Resolves API keys from environment variables.
        Supports any $VAR_NAME pattern in the YAML value:
          - api_key: $ENV           → reads LLM_API_KEY env var
          - api_key: $LLM_API_KEY   → reads LLM_API_KEY env var
          - api_key: $GROQ_API_KEY  → reads GROQ_API_KEY env var
          - api_key: sk-xxx...      → used as-is (literal value)
        This keeps secrets out of the YAML file.
        """
        if v and isinstance(v, str) and v.startswith("$"):
            env_var = v[1:] if v != "$ENV" else "LLM_API_KEY"
            resolved = os.environ.get(env_var)
            if resolved:
                return resolved
            # Fallback: also try LLM_API_KEY for any $... pattern
            return os.environ.get("LLM_API_KEY")
        return v

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        allowed = {"openai", "groq", "ollama", "anthropic", "google-gla", "mistral"}
        normalised = v.strip().lower()
        if normalised not in allowed:
            raise ValueError(
                f"LLM provider '{v}' is not in the allowed list: {allowed}. "
                "Add it explicitly to config.py if you are sure it is safe."
            )
        return normalised

    @model_validator(mode="after")
    def warn_if_no_api_key_for_remote_provider(self) -> "LLMConfig":
        """Emit a warning (not an error) if using a remote provider without a key."""
        if self.provider not in ("ollama",) and not self.api_key:
            import warnings
            warnings.warn(
                f"No api_key set for provider '{self.provider}'. "
                "The agent will likely fail when calling the LLM. "
                "Set api_key in agent-config.yaml or via the LLM_API_KEY environment variable.",
                stacklevel=2,
            )
        return self


class PipelineConfig(BaseModel):
    """Tuning knobs for the optimization pipeline itself."""

    # How many hypothesis→validation iterations to allow before giving up.
    # Increase for local/offline models (Ollama) that may need more tries.
    # Decrease for rate-limited API providers to conserve quota.
    max_optimization_attempts: int = Field(default=3, ge=1, le=10)

    @field_validator("max_optimization_attempts")
    @classmethod
    def validate_attempts(cls, v: int) -> int:
        if v < 1:
            raise ValueError("max_optimization_attempts must be at least 1.")
        if v > 10:
            raise ValueError("max_optimization_attempts must not exceed 10 (prevents runaway LLM costs).")
        return v


class AgentConfig(BaseModel):
    database: DBConfig = Field(default_factory=DBConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)


def load_config(config_path: str = "agent-config.yaml") -> AgentConfig:
    """
    Loads configuration from a YAML file.
    All fields are validated by Pydantic — invalid configs raise immediately
    rather than causing subtle runtime failures.
    """
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)
            if data is None:
                data = {}
            return AgentConfig(
                database=data.get("database", {}),
                llm=data.get("llm", {}),
                pipeline=data.get("pipeline", {}),
            )
    return AgentConfig()
