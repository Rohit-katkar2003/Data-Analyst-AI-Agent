import pandas as pd
from typing import Dict, List, Any, Optional
from datetime import datetime

class AnalystState:
    def __init__(self, df: pd.DataFrame, user_query: str = ""):
        self.df = df
        self.user_query = user_query
        self.enriched_query = ""
        self.schema_info = ""
        self.missing_info = ""
        self.outlier_info = ""
        self.data_quality_score = 0.0
        self.eda_summary = ""
        self.statistical_tests = ""
        self.trend_analysis = ""
        self.insights = ""
        self.analysis_plan = ""
        self.executed_code = ""
        self.code_output = ""
        self.visualizations: List[str] = []
        self.final_report = ""
        self.analysis_start_time: Optional[datetime] = None
        self.analysis_end_time: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'user_query': self.user_query,
            'data_quality_score': self.data_quality_score,
            'missing_info': self.missing_info,
            'outlier_info': self.outlier_info,
            'insights': self.insights,
            'final_report': self.final_report,
            'statistical_tests': self.statistical_tests,
            'trend_analysis': self.trend_analysis
        }