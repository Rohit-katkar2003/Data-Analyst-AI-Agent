from agents.workflow import app   # or APP – must match workflow.py
from scipy import stats
import pandas as pd
import time
from typing import Dict, Any
from core.logger import setup_logger
from agents.state import AnalystState

logger = setup_logger(__name__)

class DataAnalystService:
    def run_analysis(self, df: pd.DataFrame, user_query: str, include_visualizations: bool = True):
        logger.info(f"Starting analysis for query: {user_query}")
        start_time = time.time()

        initial_state = {
            "df": df,
            "stats": stats,
            "pd": pd,
            "user_query": user_query,
            "enriched_query": "",
            "schema_info": "",
            "missing_info": "",
            "outlier_info": "",
            "data_quality_score": 0.0,
            "eda_summary": "",
            "statistical_tests": "",
            "trend_analysis": "",
            "insights": "",
            "analysis_plan": "",
            "executed_code": "",
            "code_output": "",
            "visualizations": [],
            "final_report": ""
        }

        try:
            result = app.invoke(initial_state)
            return {
                "success": True,
                "result": result,
                "execution_time": time.time() - start_time
            }
        except Exception as e:
            logger.error(f"Analysis failed: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "execution_time": time.time() - start_time
            }
