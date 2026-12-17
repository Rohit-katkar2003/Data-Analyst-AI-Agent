"""Analysis service: runs the LangGraph workflow with MCP tools and tracing."""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import pandas as pd

from agents.workflow import app as graph
from core.config import BASE_DIR, settings
from core.observability import flush, get_callback_handler, trace_analysis
from tools.mcp_client import open_mcp_toolkit

logger = logging.getLogger(__name__)

STAGE_LABELS = {
    "data_understanding": "Profiling dataset",
    "eda_engine": "Running exploratory analysis",
    "analysis_agent": "Agent is querying the data",
    "generate_insights": "Synthesising insights",
    "visualization": "Building charts",
    "report": "Rendering report",
}


def _initial_state(
    df: pd.DataFrame,
    user_query: str,
    llm_config: dict | None = None,
) -> dict:
    return {
        "df": df,
        "user_query": user_query,
        "llm_config": llm_config or {},
        "enriched_query": "",
        "schema_info": "",
        "missing_info": "",
        "outlier_info": "",
        "data_quality_score": 0.0,
        "quality_breakdown": {},
        "facts": {},
        "eda_summary": "",
        "statistical_tests": "",
        "trend_analysis": "",
        "agent_answer": "",
        "analysis_plan": "",
        "tool_trace": [],
        "tool_catalogue": [],
        "mcp_info": {},
        "code_output": "",
        "executed_code": "",
        "insights": {},
        "insights_markdown": "",
        "charts": [],
        "visualizations": [],
        "final_report": "",
        "report_id": "",
        "trace_id": "",
        "trace_url": "",
        "errors": [],
        "timings": {},
    }


def _ensure_dataset_path(df: pd.DataFrame, dataset_path: str | None) -> tuple[str, bool]:
    if dataset_path and Path(dataset_path).exists():
        return str(dataset_path), False
    path = BASE_DIR / settings.UPLOAD_DIR / f"session_{uuid.uuid4().hex[:10]}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return str(path), True


def _build_payload(
    state: dict,
    *,
    execution_time: float,
    trace_id: str,
    trace_url: str | None,
    mcp_info: dict,
) -> dict:
    facts = state.get("facts") or {}
    overview = facts.get("dataset") or {}
    insights = state.get("insights") or {}
    quality = state.get("quality_breakdown") or {}
    charts = state.get("charts") or []
    tool_trace = state.get("tool_trace") or []
    llm_config = state.get("llm_config") or {}

    return {
        "success": True,
        "insights": insights,
        "insights_markdown": state.get("insights_markdown", ""),
        "charts": charts,
        "data_quality_score": state.get("data_quality_score", 0.0),
        "quality_breakdown": quality,
        "execution_time": round(execution_time, 2),
        "total_rows": int(overview.get("rows", len(state.get("df", [])))),
        "total_columns": int(overview.get("columns", 0)),
        "missing_count": int(overview.get("missing_cells", 0)),
        "duplicate_rows": int(overview.get("duplicate_rows", 0)),
        "summary": (state.get("agent_answer") or "")[:1200],
        "agent_answer": state.get("agent_answer", ""),
        "tool_trace": tool_trace,
        "tool_catalogue": state.get("tool_catalogue") or [],
        "mcp": mcp_info,
        "dataset_id": state.get("dataset_id", ""),
        "report_id": state.get("report_id", ""),
        "report_path": state.get("final_report", ""),
        "trace_id": trace_id,
        "trace_url": trace_url,
        "timings": state.get("timings") or {},
        "errors": state.get("errors") or [],
        "provider": llm_config.get("provider") or settings.resolved_provider,
        "model": llm_config.get("model") or settings.active_model,
        "chart_count": len(charts),
        "tool_call_count": len(tool_trace),
        "schema_info": state.get("schema_info", ""),
        "missing_info": state.get("missing_info", ""),
        "outlier_info": state.get("outlier_info", ""),
        "statistical_tests": state.get("statistical_tests", ""),
        "trend_analysis": state.get("trend_analysis", ""),
        "eda_summary": state.get("eda_summary", ""),
    }


class DataAnalystService:
    async def run_analysis_async(
        self,
        df: pd.DataFrame,
        user_query: str,
        *,
        dataset_path: str | None = None,
        session_id: str | None = None,
        llm_config: dict | None = None,
        progress: Callable[[dict], None] | None = None,
    ) -> dict:
        started = time.perf_counter()
        dataset_path, temporary = _ensure_dataset_path(df, dataset_path)
        initial = _initial_state(df, user_query, llm_config)
        initial["dataset_id"] = Path(dataset_path).stem
        handler = get_callback_handler()
        callbacks = [handler] if handler is not None else []

        dataset_meta = {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "path": Path(dataset_path).name,
        }

        try:
            with trace_analysis(
                name="data-analysis",
                user_query=user_query,
                dataset_meta=dataset_meta,
                session_id=session_id,
            ) as trace:
                initial["trace_id"] = trace.trace_id
                initial["trace_url"] = trace.url or ""

                async with open_mcp_toolkit(dataset_path) as toolkit:
                    mcp_info = {
                        "connected": toolkit.connected,
                        "error": toolkit.error,
                        "tools": toolkit.public_infos(),
                    }
                    config = {
                        "callbacks": callbacks,
                        "configurable": {
                            "mcp_tools": toolkit.tools,
                            "mcp_info": mcp_info,
                        },
                    }
                    if progress:
                        progress({"type": "stage", "node": "start", "label": "Starting analysis"})

                    result = await graph.ainvoke(initial, config=config)
                    result["trace_id"] = trace.trace_id
                    result["trace_url"] = trace.url or ""
                    result["mcp_info"] = mcp_info

                    execution_time = time.perf_counter() - started
                    payload = _build_payload(
                        result,
                        execution_time=execution_time,
                        trace_id=trace.trace_id,
                        trace_url=trace.url,
                        mcp_info=mcp_info,
                    )

                    # Observability scores.
                    trace.score("data_quality", float(payload["data_quality_score"]))
                    trace.score("insight_groundedness", 1.0 if (payload["insights"] or {}).get("grounded") else 0.0)
                    trace.score("latency_seconds", round(execution_time, 2))
                    trace.score("tool_calls", float(payload["tool_call_count"]))
                    trace.score("chart_count", float(payload["chart_count"]))
                    trace.update(output={
                        "headline": (payload["insights"] or {}).get("headline", ""),
                        "execution_time": round(execution_time, 2),
                        "tool_calls": payload["tool_call_count"],
                    })

                    return {"success": True, "result": payload, "execution_time": execution_time}
        except Exception as exc:
            logger.exception("Analysis failed")
            return {
                "success": False,
                "error": f"{type(exc).__name__}: {exc}",
                "execution_time": time.perf_counter() - started,
            }
        finally:
            if temporary:
                try:
                    Path(dataset_path).unlink(missing_ok=True)
                except Exception:
                    pass
            flush()

    async def run_analysis_stream(
        self,
        df: pd.DataFrame,
        user_query: str,
        *,
        dataset_path: str | None = None,
        session_id: str | None = None,
        llm_config: dict | None = None,
    ) -> AsyncIterator[dict]:
        """Yield stage events, then a final ``result`` event."""
        started = time.perf_counter()
        dataset_path, temporary = _ensure_dataset_path(df, dataset_path)
        initial = _initial_state(df, user_query, llm_config)
        initial["dataset_id"] = Path(dataset_path).stem
        handler = get_callback_handler()
        callbacks = [handler] if handler is not None else []
        dataset_meta = {"rows": int(len(df)), "columns": int(len(df.columns))}

        try:
            with trace_analysis(
                name="data-analysis-stream",
                user_query=user_query,
                dataset_meta=dataset_meta,
                session_id=session_id,
            ) as trace:
                initial["trace_id"] = trace.trace_id
                initial["trace_url"] = trace.url or ""
                yield {"type": "stage", "node": "start", "label": "Starting analysis"}

                async with open_mcp_toolkit(dataset_path) as toolkit:
                    mcp_info = {
                        "connected": toolkit.connected,
                        "error": toolkit.error,
                        "tools": toolkit.public_infos(),
                    }
                    config = {
                        "callbacks": callbacks,
                        "configurable": {
                            "mcp_tools": toolkit.tools,
                            "mcp_info": mcp_info,
                        },
                    }

                    state = dict(initial)
                    async for update in graph.astream(initial, config=config, stream_mode="updates"):
                        for node, values in (update or {}).items():
                            if isinstance(values, dict):
                                state.update(values)
                            yield {
                                "type": "stage",
                                "node": node,
                                "label": STAGE_LABELS.get(node, node.replace("_", " ").title()),
                                "timings": (values or {}).get("timings", {}) if isinstance(values, dict) else {},
                            }

                    state["trace_id"] = trace.trace_id
                    state["trace_url"] = trace.url or ""
                    state["mcp_info"] = mcp_info
                    execution_time = time.perf_counter() - started
                    payload = _build_payload(
                        state,
                        execution_time=execution_time,
                        trace_id=trace.trace_id,
                        trace_url=trace.url,
                        mcp_info=mcp_info,
                    )
                    trace.score("data_quality", float(payload["data_quality_score"]))
                    trace.score("insight_groundedness", 1.0 if (payload["insights"] or {}).get("grounded") else 0.0)
                    trace.score("latency_seconds", round(execution_time, 2))
                    trace.score("tool_calls", float(payload["tool_call_count"]))
                    trace.score("chart_count", float(payload["chart_count"]))
                    yield {"type": "result", "data": payload}
        except Exception as exc:
            logger.exception("Streaming analysis failed")
            yield {"type": "error", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            if temporary:
                try:
                    Path(dataset_path).unlink(missing_ok=True)
                except Exception:
                    pass
            flush()

    def run_analysis(
        self,
        df: pd.DataFrame,
        user_query: str,
        include_visualizations: bool = True,
        *,
        dataset_path: str | None = None,
        llm_config: dict | None = None,
    ) -> dict:
        """Synchronous wrapper for scripts and evals."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.run_analysis_async(
                    df,
                    user_query,
                    dataset_path=dataset_path,
                    llm_config=llm_config,
                )
            )
        raise RuntimeError("run_analysis() cannot be called from a running event loop; use run_analysis_async().")
