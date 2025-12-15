from typing import TypedDict, List, Dict, Any
import pandas as pd

class AnalystState(TypedDict):
    df: pd.DataFrame
    user_query: str
    enriched_query: str
    schema_info: str
    missing_info: str
    outlier_info: str
    data_quality_score: float
    eda_summary: str
    statistical_tests: str
    trend_analysis: str
    insights: str
    analysis_plan: str
    executed_code: str
    code_output: str
    visualizations: List[str]
    final_report: str