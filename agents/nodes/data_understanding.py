from __future__ import annotations

import time

from agents.state import AnalystState
from utils.data_profiling import (
    advanced_missing_analysis,
    advanced_outlier_analysis,
    coerce_datetimes,
    compute_quality_breakdown,
    detect_schema,
)
from utils.facts import build_fact_sheet
from utils.query_enrichment import enrich_query


def data_understanding_node(state: AnalystState) -> dict:
    """Profile the dataset and build the fact sheet."""
    started = time.perf_counter()
    df = coerce_datetimes(state["df"])
    query = state.get("user_query", "")

    quality = compute_quality_breakdown(df)
    facts = build_fact_sheet(df, query)

    timings = dict(state.get("timings") or {})
    timings["data_understanding"] = round(time.perf_counter() - started, 3)

    return {
        "df": df,
        "schema_info": detect_schema(df),
        "missing_info": advanced_missing_analysis(df),
        "outlier_info": advanced_outlier_analysis(df),
        "data_quality_score": quality["overall"],
        "quality_breakdown": quality,
        "facts": facts,
        "enriched_query": enrich_query(query),
        "timings": timings,
    }
