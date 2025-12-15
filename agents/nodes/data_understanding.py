from typing import Dict, Any
from agents.state import AnalystState
from utils.data_profiling import detect_schema, advanced_missing_analysis, advanced_outlier_analysis, compute_data_quality_score
from utils.query_enrichment import enrich_query

def data_understanding_node(state: AnalystState) -> AnalystState:
    """Comprehensive data profiling"""
    df = state["df"]
    state["schema_info"] = detect_schema(df)
    state["missing_info"] = advanced_missing_analysis(df)
    state["outlier_info"] = advanced_outlier_analysis(df)
    state["data_quality_score"] = compute_data_quality_score(df)
    state["enriched_query"] = enrich_query(state["user_query"])
    return state