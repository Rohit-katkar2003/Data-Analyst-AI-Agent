from typing import Dict, Any
from datetime import datetime
from agents.state import AnalystState
from utils.html_formatter import generate_html_report

def report_node(state: AnalystState) -> AnalystState:
    """Generate beautiful HTML report"""
    report_data = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "query": state["user_query"],
        "data_quality_score": state["data_quality_score"],
        "missing_info": state["missing_info"],
        "outlier_info": state["outlier_info"],
        "insights": state["insights"],
        "statistical_tests": state["statistical_tests"],
        "trend_analysis": state["trend_analysis"]
    }
    
    filename = "enhanced_analyst_report.html"
    report_path = generate_html_report(report_data, state, filename)
    
    state["final_report"] = f"✅ Enhanced HTML report saved as {report_path}"
    return state