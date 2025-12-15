import time
import pandas as pd
from typing import Dict, Any
from core.logger import setup_logger
from agents.workflow import app
from agents.state import AnalystState
from app.models import AnalystState as StateModel

logger = setup_logger(__name__)

class DataAnalystService:
    def __init__(self):
        self.logger = logger
    
    def run_analysis(self, df: pd.DataFrame, user_query: str, include_visualizations: bool = True) -> Dict[str, Any]:
        """Run the enhanced data analyst workflow"""
        self.logger.info(f"Starting analysis for query: {user_query}")
        start_time = time.time()
        
        # Create initial state
        initial_state: AnalystState = {
            "df": df,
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
        
        # Execute workflow
        try:
            result = app.invoke(initial_state)
            execution_time = time.time() - start_time
            
            self.logger.info(f"Analysis completed successfully in {execution_time:.2f} seconds")
            
            return {
                "success": True,
                "result": result,
                "execution_time": execution_time
            }
            
        except Exception as e:
            self.logger.error(f"Analysis failed: {str(e)}")
            execution_time = time.time() - start_time
            return {
                "success": False,
                "error": str(e),
                "execution_time": execution_time
            }