"""
12-Factor Application Configuration (Fail-Fast Validation)
==========================================================
Concept — Fail-Fast Configuration:
  Production AI services validate all secrets, timeouts, and agent safety budgets
  at startup. Crashing cleanly on boot is far safer than discovering a missing
  API key or misconfigured recursion limit during a live customer refund.
"""

# Python standard library: caches function results in memory (used here for a singleton Settings object)
from functools import lru_cache

# Python standard library: provides strict static type annotations like Literal["a", "b"]
from typing import Literal

# Pydantic v2: runtime data validation, SecretStr masking (prevents secrets leaking in logs), and validators
from pydantic import Field, SecretStr, field_validator

# Pydantic Settings: loads typed configuration from `.env` files and OS environment variables
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings validated once at startup."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore unrelated shell environment variables on macOS/Docker
    )

    # --- Secrets (masked automatically in repr/logs via SecretStr) ---
    gemini_api_key: SecretStr = Field(..., description="Google AI Studio API key")
    app_api_key: SecretStr = Field(..., description="Caller secret validated in X-API-Key header")

    # --- Gemini Model Configuration ---
    gemini_model: str = Field(default="gemini-4-hydrogen", min_length=3)
    gemini_thinking_level: Literal["minimal", "low", "medium", "high"] | None = Field(
        default="low",
        description="Controls Gemini 3+/4 reasoning effort; lower = faster tool-calling latency.",
    )
    gemini_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    gemini_max_output_tokens: int = Field(default=1536, ge=128, le=8192)
    gemini_timeout_seconds: int = Field(default=35, ge=5, le=120)

    # --- SQLite Persistence Paths ---
    ops_db_path: str = Field(default="data/ops_data.db", min_length=1)
    checkpoint_db_path: str = Field(default="data/agent_checkpoints.db", min_length=1)

    # --- Agent Safety & Execution Bounds ---
    # Hard limit on LLM reasoning turns per user request (prevents runaway token spend)
    max_agent_steps: int = Field(default=6, ge=1, le=20)
    # Sliding window size of messages passed to Gemini (prevents context-window bloat)
    max_history_messages: int = Field(default=24, ge=4, le=100)
    # Max seconds any single tool call may run before being cancelled
    tool_timeout_seconds: int = Field(default=10, ge=1, le=60)
    # Max seconds a request waits for another in-flight request on the same thread_id
    thread_lock_timeout_seconds: float = Field(default=5.0, ge=0.5, le=60.0)

    # --- Runtime, Security & Backpressure ---
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    max_concurrent_agent_runs: int = Field(default=10, ge=1, le=100)
    max_request_body_bytes: int = Field(default=131_072, ge=4096, le=2_097_152)
    rate_limit_requests: int = Field(default=30, ge=1, le=10_000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    @property
    def langgraph_recursion_limit(self) -> int:
        """
        Concept — LangGraph Recursion Limit:
          LangGraph counts EVERY node transition as a 'superstep'. One agent cycle
          visits up to 3 nodes (reason -> approval_gate -> execute_tools), so we set
          recursion_limit generously above `max_agent_steps` as a secondary circuit breaker.
        """
        return self.max_agent_steps * 4 + 6

    @field_validator("gemini_api_key", "app_api_key")
    @classmethod
    def reject_placeholder_secrets(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if not raw or raw.startswith("replace_with_"):
            raise ValueError(
                "Secret is empty or still set to the .env.example placeholder. "
                "Update your .env file with real credentials."
            )
        return SecretStr(raw)

    @field_validator("gemini_thinking_level", mode="before")
    @classmethod
    def empty_string_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton settings loader; call `get_settings.cache_clear()` in pytest after env changes."""
    return Settings()  # type: ignore[call-arg]