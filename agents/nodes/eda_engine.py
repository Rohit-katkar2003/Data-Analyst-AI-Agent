from __future__ import annotations

import time

import numpy as np
import pandas as pd

from agents.state import AnalystState
from utils.data_profiling import categorical_columns, numeric_columns
from utils.statistical_analysis import analyze_trends, perform_statistical_tests


def eda_engine_node(state: AnalystState) -> dict:
    """Deep exploratory analysis: distributions, categories, tests, trends."""
    started = time.perf_counter()
    df = state["df"]
    numeric = numeric_columns(df)
    categorical = categorical_columns(df)

    summary: list[str] = ["### Statistical summary"]
    if numeric:
        desc = df[numeric].describe().T
        summary.append(desc.to_string())
        percentiles = df[numeric].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).T
        summary.append("\n### Percentiles (5/25/50/75/95)")
        summary.append(percentiles.to_string())

    if categorical:
        summary.append("\n### Categorical overview")
        for col in categorical[:5]:
            counts = df[col].value_counts(dropna=True)
            if counts.empty:
                continue
            top = ", ".join(f"{idx} ({val:,})" for idx, val in counts.head(5).items())
            summary.append(f"- {col}: {df[col].nunique(dropna=True)} unique | top: {top}")

    statistical_tests = perform_statistical_tests(df, state.get("user_query", ""))
    primary_metric = (state.get("facts") or {}).get("primary_metric")
    trend_analysis = analyze_trends(df, primary_metric)
    summary.append("\n" + statistical_tests)
    summary.append("\n" + trend_analysis)

    timings = dict(state.get("timings") or {})
    timings["eda_engine"] = round(time.perf_counter() - started, 3)

    return {
        "eda_summary": "\n".join(summary),
        "statistical_tests": statistical_tests,
        "trend_analysis": trend_analysis,
        "timings": timings,
    }
