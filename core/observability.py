"""Langfuse observability helpers.

Everything degrades gracefully: if Langfuse is not configured (or the SDK is
missing) the helpers become no-ops so the analyst keeps working.
"""
from __future__ import annotations

import contextlib
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator

from core.config import settings

logger = logging.getLogger(__name__)

_client = None
_handler = None
_initialised = False


def init_observability():
    """Initialise the Langfuse client + LangChain callback handler once."""
    global _client, _handler, _initialised
    if _initialised:
        return _client
    _initialised = True

    if not settings.langfuse_configured:
        logger.info("Langfuse not configured - tracing disabled")
        return None

    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        _client = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
            environment=settings.ENVIRONMENT,
            release=settings.VERSION,
        )
        _handler = CallbackHandler(public_key=settings.LANGFUSE_PUBLIC_KEY)
        logger.info("Langfuse tracing enabled (host=%s)", settings.LANGFUSE_HOST)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Langfuse initialisation failed: %s", exc)
        _client = None
        _handler = None
    return _client


def get_langfuse():
    if not _initialised:
        init_observability()
    return _client


def get_callback_handler():
    if not _initialised:
        init_observability()
    return _handler


def langfuse_status() -> dict:
    client = get_langfuse()
    return {
        "enabled": settings.langfuse_configured,
        "connected": client is not None,
        "host": settings.LANGFUSE_HOST if settings.langfuse_configured else None,
    }


@dataclass
class TraceContext:
    trace_id: str
    url: str | None = None
    _span: Any = None
    _client: Any = None
    metadata: dict = field(default_factory=dict)

    def update(self, **kwargs: Any) -> None:
        if self._span is None:
            return
        try:
            self._span.update(**kwargs)
        except Exception:
            pass

    def score(self, name: str, value: float | str, comment: str | None = None) -> None:
        if self._client is None:
            return
        try:
            self._client.create_score(
                trace_id=self.trace_id,
                name=name,
                value=value,
                comment=comment,
            )
        except Exception:
            pass


@contextlib.contextmanager
def trace_analysis(
    *,
    name: str,
    user_query: str,
    dataset_meta: dict | None = None,
    session_id: str | None = None,
) -> Iterator[TraceContext]:
    """Open a Langfuse span for one analysis run.

    Yields a :class:`TraceContext` even when tracing is disabled, so callers can
    use it unconditionally.
    """
    client = get_langfuse()
    trace_id = client.create_trace_id(seed=uuid.uuid4().hex) if client else uuid.uuid4().hex
    ctx = TraceContext(trace_id=trace_id, _client=client)

    if client is None:
        yield ctx
        return

    try:
        with client.start_as_current_observation(
            name=name,
            as_type="span",
            trace_context={"trace_id": trace_id},
            input={"query": user_query, "dataset": dataset_meta or {}},
            metadata={"session_id": session_id, **({"dataset": dataset_meta} if dataset_meta else {})},
        ) as span:
            ctx._span = span
            try:
                ctx.url = client.get_trace_url(trace_id=trace_id)
            except Exception:
                ctx.url = None
            try:
                yield ctx
            finally:
                try:
                    span.update(output={"status": "completed"})
                except Exception:
                    pass
    except Exception as exc:  # pragma: no cover - tracing must never break analysis
        logger.warning("Langfuse span failed: %s", exc)
        yield ctx


def flush() -> None:
    client = get_langfuse()
    if client is not None:
        try:
            client.flush()
        except Exception:
            pass
