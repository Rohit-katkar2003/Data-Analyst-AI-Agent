from typing import Dict, Any
from langgraph.graph import StateGraph, END
from agents.state import AnalystState
from agents.nodes.data_understanding import data_understanding_node
from agents.nodes.eda_engine import eda_engine_node
from agents.nodes.analysis_planner import plan_analysis_node
from agents.nodes.code_executor import execute_code_node
from agents.nodes.insights_generator import generate_insights_node
from agents.nodes.visualizer import visualization_node
from agents.nodes.reporter import report_node

def create_workflow() -> StateGraph:
    """Create the enhanced data analyst workflow"""
    workflow = StateGraph(AnalystState)
    
    workflow.add_node("data_understanding", data_understanding_node)
    workflow.add_node("eda_engine", eda_engine_node)
    workflow.add_node("plan_analysis", plan_analysis_node)
    workflow.add_node("execute_code", execute_code_node)
    workflow.add_node("generate_insights", generate_insights_node)
    workflow.add_node("visualization", visualization_node)
    workflow.add_node("report", report_node)
    
    workflow.set_entry_point("data_understanding")
    workflow.add_edge("data_understanding", "eda_engine")
    workflow.add_edge("eda_engine", "plan_analysis")
    workflow.add_edge("plan_analysis", "execute_code")
    workflow.add_edge("execute_code", "generate_insights")
    workflow.add_edge("generate_insights", "visualization")
    workflow.add_edge("visualization", "report")
    workflow.add_edge("report", END)
    
    return workflow

# Create the compiled workflow
workflow = create_workflow()
app = workflow.compile()