"""Central application configuration.

Reads from `.env` and the process environment.  The project historically used
Google Gemini; it now defaults to SenseNova (OpenAI-compatible) while keeping
Gemini as an optional fallback.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    # ------------------------------------------------------------------ app
    PROJECT_NAME: str = "Data Analyst AI Agent"
    VERSION: str = "2.0.0"
    API_V1_STR: str = "/api/v1"
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"
    CORS_ORIGINS: str = "*"

    # ------------------------------------------------------------------ LLM
    # "sensenova" (default) or "google"
    LLM_PROVIDER: Literal["sensenova", "google"] = "sensenova"

    SENSENOVA_API_KEY: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "SENSENOVA_API_KEY", "SENSNOVA_API_KEY", "sensnova_api_key"
        ),
    )
    SENSENOVA_MODEL: str = Field(
        default="sensenova-6.8-flash-lite",
        validation_alias=AliasChoices(
            "SENSENOVA_MODEL", "SENSNOVA_MODEL", "sensnova_model"
        ),
    )
    SENSENOVA_BASE_URL: str = Field(
        default="https://token.sensenova.ai/v1",
        validation_alias=AliasChoices(
            "SENSENOVA_BASE_URL", "SENSNOVA_BASE_URL", "sensnova_base_url"
        ),
    )

    GOOGLE_API_KEY: str | None = None
    GOOGLE_MODEL: str = "gemini-2.5-flash-lite"

    LLM_TEMPERATURE: float = 0.2
    # SenseNova is a reasoning model: reasoning tokens count toward this budget,
    # so leave generous headroom for the final JSON.
    LLM_MAX_TOKENS: int = 8192
    LLM_TIMEOUT_SECONDS: int = 120
    MAX_AGENT_STEPS: int = 6

    # ---------------------------------------------------------- observability
    LANGFUSE_ENABLED: bool = True
    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: str | None = None
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    # ------------------------------------------------------------------ MCP
    MCP_ENABLED: bool = True
    MCP_CONFIG_PATH: str = "mcp_config.json"
    MCP_DATA_SERVER: str = "mcp_servers/data_server.py"
    MCP_TIMEOUT_SECONDS: int = 60

    # --------------------------------------------------------------- storage
    UPLOAD_DIR: str = "uploads"
    REPORT_DIR: str = "reports"
    EVAL_DIR: str = "evals/results"
    MAX_UPLOAD_MB: int = 25
    MAX_ROWS: int = 200_000
    MAX_PREVIEW_ROWS: int = 50

    # --------------------------------------------------------------- helpers
    @property
    def resolved_provider(self) -> str:
        """Return the provider that actually has credentials configured."""
        if self.LLM_PROVIDER == "sensenova" and self.SENSENOVA_API_KEY:
            return "sensenova"
        if self.GOOGLE_API_KEY:
            return "google"
        if self.SENSENOVA_API_KEY:
            return "sensenova"
        return "none"

    @property
    def llm_configured(self) -> bool:
        return self.resolved_provider != "none"

    @property
    def langfuse_configured(self) -> bool:
        return bool(
            self.LANGFUSE_ENABLED
            and self.LANGFUSE_PUBLIC_KEY
            and self.LANGFUSE_SECRET_KEY
        )

    @property
    def active_model(self) -> str:
        if self.resolved_provider == "google":
            return self.GOOGLE_MODEL
        return self.SENSENOVA_MODEL

    def ensure_dirs(self) -> None:
        for directory in (self.UPLOAD_DIR, self.REPORT_DIR, self.EVAL_DIR):
            (BASE_DIR / directory).mkdir(parents=True, exist_ok=True)

    def public_dict(self) -> dict:
        """Configuration safe to expose to the browser (no secrets)."""
        return {
            "project": self.PROJECT_NAME,
            "version": self.VERSION,
            "environment": self.ENVIRONMENT,
            "provider": self.resolved_provider,
            "model": self.active_model,
            "base_url": self.SENSENOVA_BASE_URL if self.resolved_provider == "sensenova" else "",
            "llm_configured": self.llm_configured,
            "langfuse_enabled": self.langfuse_configured,
            "mcp_enabled": self.MCP_ENABLED,
            "max_upload_mb": self.MAX_UPLOAD_MB,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


settings = get_settings()

# Langfuse's SDK reads credentials from the environment.  Export them once so
# both the explicit client and the LangChain callback handler agree.
if settings.langfuse_configured:
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.LANGFUSE_PUBLIC_KEY or "")
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.LANGFUSE_SECRET_KEY or "")
    os.environ.setdefault("LANGFUSE_HOST", settings.LANGFUSE_HOST)
