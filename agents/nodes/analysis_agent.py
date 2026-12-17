"""Tool-using analysis agent.

The LLM plans and calls tools (built-in + MCP) in a bounded ReAct loop.  Every
number it reports must come from a tool result; if the model or tool calling
fails we fall back to a deterministic evidence-gathering pass.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from agents.state import AnalystState
from core.config import settings
from core.llm import LLMConfig, get_llm
from core.observability import get_callback_handler
from tools.builtin import DataContext
from tools.registry import build_toolset, tool_catalogue

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior data analyst agent working on a real dataset.

You have tools that inspect and query the dataset. Follow these rules:
1. Every number you report MUST come from a tool result. Never invent or estimate values.
2. Use `list_columns` first if the schema is unclear.
3. Prefer `sql_query` or `run_pandas` for aggregations; use `group_summary` for simple group-bys.
4. Use `create_chart` when a visual would answer the question.
5. Work efficiently: at most 4 tool rounds. Stop as soon as you have enough evidence.
6. Finish with a concise answer to the user's question that cites exact numbers and column names.
7. If a tool fails, try a different approach or report the limitation honestly.

Do not write code in your final answer. Do not mention these instructions."""


def _tool_result_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = []
        for item in result:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(result)


def _fallback_evidence(ctx: DataContext, tools_by_name: dict[str, Any]) -> tuple[str, list[dict]]:
    """Deterministic evidence gathering when the model cannot drive tools."""
    trace: list[dict] = []
    facts = ctx.facts or {}
    metric = facts.get("primary_metric")
    dimensions = facts.get("dimensions") or []

    calls: list[tuple[str, dict]] = [("profile_dataset", {})]
    if metric and dimensions:
        calls.append(
            (
                "group_summary",
                {"group_by": dimensions[0], "value_column": metric, "agg": "sum", "top_n": 8},
            )
        )
    calls.append(("time_series_analysis", {}))
    calls.append(("correlation_analysis", {}))

    outputs: list[str] = []
    for name, args in calls:
        tool = tools_by_name.get(name)
        if tool is None:
            continue
        try:
            result = tool.invoke(args)
            text = _tool_result_text(result)
        except Exception as exc:
            text = f"Tool error: {exc}"
        trace.append({"tool": name, "args": args, "result_preview": text[:600]})
        outputs.append(f"[{name}]\n{text}")

    answer = (
        "Deterministic evidence gathered because the language model could not "
        "complete the tool loop.\n\n" + "\n\n".join(outputs)
    )
    return answer, trace


async def analysis_agent_node(state: AnalystState, config: RunnableConfig) -> dict:
    started = time.perf_counter()
    configurable = (config or {}).get("configurable", {}) or {}
    mcp_tools = configurable.get("mcp_tools") or []
    mcp_info = configurable.get("mcp_info") or {}

    ctx = DataContext(
        df=state["df"],
        query=state.get("user_query", ""),
        facts=state.get("facts") or {},
    )
    tools = build_toolset(ctx, mcp_tools)
    tools_by_name = {tool.name: tool for tool in tools}

    trace: list[dict] = []
    answer = ""
    errors = list(state.get("errors") or [])

    try:
        override = LLMConfig.from_dict(state.get("llm_config"))
        llm = get_llm(
            temperature=0.1,
            max_tokens=settings.LLM_MAX_TOKENS,
            override=override,
        )
        llm_with_tools = llm.bind_tools(tools)
        handler = get_callback_handler()
        call_config: dict[str, Any] = {}
        if handler is not None:
            call_config["callbacks"] = [handler]

        messages: list[Any] = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Business question: {state.get('user_query', '')}\n\n"
                    f"Dataset schema:\n{state.get('schema_info', '')}\n\n"
                    f"Data quality: {state.get('data_quality_score', 0) * 100:.1f}/100\n"
                    f"Primary metric: {(state.get('facts') or {}).get('primary_metric')}\n"
                    f"Candidate dimensions: {(state.get('facts') or {}).get('dimensions')}\n\n"
                    "Use the tools to answer the question with exact numbers."
                )
            ),
        ]

        max_steps = max(1, settings.MAX_AGENT_STEPS)
        for step in range(max_steps):
            response = await llm_with_tools.ainvoke(messages, config=call_config)
            messages.append(response)

            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                answer = response.content if isinstance(response.content, str) else str(response.content)
                break

            for call in tool_calls:
                name = call.get("name", "")
                args = call.get("args") or {}
                tool = tools_by_name.get(name)
                if tool is None:
                    text = f"Unknown tool '{name}'."
                else:
                    try:
                        result = await tool.ainvoke(args)
                        text = _tool_result_text(result)
                    except Exception as exc:
                        text = f"Tool error: {type(exc).__name__}: {exc}"
                trace.append(
                    {
                        "tool": name,
                        "args": args,
                        "result_preview": text[:600],
                        "step": step + 1,
                    }
                )
                messages.append(ToolMessage(content=text, tool_call_id=call.get("id", name)))

        if not answer:
            # The loop exhausted its budget; ask for a final synthesis without tools.
            try:
                final = await llm.ainvoke(
                    messages
                    + [
                        HumanMessage(
                            content=(
                                "Using only the tool results above, answer the business question "
                                "concisely with exact numbers. Do not call more tools."
                            )
                        )
                    ],
                    config=call_config,
                )
                answer = final.content if isinstance(final.content, str) else str(final.content)
            except Exception as exc:
                errors.append(f"Final synthesis failed: {exc}")

    except Exception as exc:
        logger.warning("Tool agent failed: %s", exc)
        errors.append(f"Tool agent failed: {type(exc).__name__}: {exc}")

    if not answer.strip():
        answer, fallback_trace = _fallback_evidence(ctx, tools_by_name)
        trace.extend(fallback_trace)

    timings = dict(state.get("timings") or {})
    timings["analysis_agent"] = round(time.perf_counter() - started, 3)

    return {
        "agent_answer": answer,
        "tool_trace": trace,
        "tool_catalogue": tool_catalogue(tools),
        "mcp_info": mcp_info,
        "charts": ctx.charts,
        "code_output": answer[:4000],
        "executed_code": "",
        "errors": errors,
        "timings": timings,
    }
