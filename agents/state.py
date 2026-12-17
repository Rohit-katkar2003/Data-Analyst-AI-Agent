from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd


class AnalystState(TypedDict, total=False):
    # input
    df: pd.DataFrame
    user_query: str
    dataset_id: str
    # Per-request LLM override (api_key / base_url / model).  Never serialised
    # into API responses or reports.
    llm_config: dict

    # profiling
    enriched_query: str
    schema_info: str
    missing_info: str
    outlier_info: str
    data_quality_score: float
    quality_breakdown: dict
    facts: dict

    # EDA
    eda_summary: str
    statistical_tests: str
    trend_analysis: str

    # agent / tools
    agent_answer: str
    analysis_plan: str
    tool_trace: list[dict]
    tool_catalogue: list[dict]
    mcp_info: dict
    code_output: str
    executed_code: str

    # insights
    insights: dict
    insights_markdown: str

    # visuals / report
    charts: list[dict]
    visualizations: list[str]
    final_report: str
    report_id: str

    # observability / diagnostics
    trace_id: str
    trace_url: str
    errors: list[str]
    timings: dict[str, Any]
