"""LLM factory.

SenseNova exposes an OpenAI-compatible endpoint, so we use ``ChatOpenAI`` with
a custom ``base_url``.  Google Gemini remains available as a fallback.

A per-request :class:`LLMConfig` can be supplied (the Streamlit UI lets users
enter their own API key / base URL / model).  When present it takes precedence
over the server-side ``.env`` configuration for that analysis only; nothing is
persisted.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from core.config import settings


class LLMNotConfiguredError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMConfig:
    """A user-supplied OpenAI-compatible endpoint."""

    api_key: str
    base_url: str
    model: str
    provider: str = "openai-compatible"

    @classmethod
    def from_dict(cls, data: dict | None) -> "LLMConfig | None":
        """Build a config from a request payload, or ``None`` if incomplete."""
        if not data:
            return None
        api_key = str(data.get("api_key") or "").strip()
        base_url = str(data.get("base_url") or "").strip()
        model = str(data.get("model") or "").strip()
        if not (base_url and model):
            return None
        # Local OpenAI-compatible servers (Ollama, LM Studio, vLLM) often need
        # no key; ChatOpenAI still requires a non-empty placeholder.
        return cls(api_key=api_key or "not-needed", base_url=base_url, model=model)

    def public_dict(self) -> dict:
        """Safe to show in the UI / report (never includes the key)."""
        return {"provider": self.provider, "model": self.model, "base_url": self.base_url}


def get_llm(
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    streaming: bool = False,
    override: LLMConfig | None = None,
    **kwargs: Any,
):
    """Return a chat model for the configured provider.

    A new instance is returned each call because LangChain chat models are cheap
    wrappers and callers may want different temperatures.
    """
    temperature = settings.LLM_TEMPERATURE if temperature is None else temperature
    max_tokens = settings.LLM_MAX_TOKENS if max_tokens is None else max_tokens

    if override is not None:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=override.model,
            api_key=override.api_key,
            base_url=override.base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=settings.LLM_TIMEOUT_SECONDS,
            max_retries=1,
            streaming=streaming,
            **kwargs,
        )

    provider = settings.resolved_provider

    if provider == "sensenova":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.SENSENOVA_MODEL,
            api_key=settings.SENSENOVA_API_KEY,
            base_url=settings.SENSENOVA_BASE_URL,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=settings.LLM_TIMEOUT_SECONDS,
            max_retries=1,
            streaming=streaming,
            **kwargs,
        )

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.GOOGLE_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=temperature,
            max_output_tokens=max_tokens,
            timeout=settings.LLM_TIMEOUT_SECONDS,
            **kwargs,
        )

    raise LLMNotConfiguredError(
        "No LLM credentials found. Set SENSENOVA_API_KEY (or GOOGLE_API_KEY) in .env, "
        "or provide an API key and base URL in the UI."
    )


@lru_cache(maxsize=1)
def llm_status() -> dict:
    return {
        "provider": settings.resolved_provider,
        "model": settings.active_model,
        "configured": settings.llm_configured,
    }
