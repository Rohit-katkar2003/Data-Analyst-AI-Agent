"""LLM factory.

SenseNova exposes an OpenAI-compatible endpoint, so we use ``ChatOpenAI`` with
a custom ``base_url``.  Google Gemini remains available as a fallback.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from core.config import settings


class LLMNotConfiguredError(RuntimeError):
    pass


def get_llm(
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    streaming: bool = False,
    **kwargs: Any,
):
    """Return a chat model for the configured provider.

    A new instance is returned each call because LangChain chat models are cheap
    wrappers and callers may want different temperatures.
    """
    provider = settings.resolved_provider
    temperature = settings.LLM_TEMPERATURE if temperature is None else temperature
    max_tokens = settings.LLM_MAX_TOKENS if max_tokens is None else max_tokens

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
        "No LLM credentials found. Set SENSENOVA_API_KEY (or GOOGLE_API_KEY) in .env."
    )


@lru_cache(maxsize=1)
def llm_status() -> dict:
    return {
        "provider": settings.resolved_provider,
        "model": settings.active_model,
        "configured": settings.llm_configured,
    }
