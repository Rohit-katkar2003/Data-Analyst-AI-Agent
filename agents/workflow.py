from __future__ import annotations

from langgraph.graph import END, StateGraph

from agents.nodes.analysis_agent import analysis_agent_node
from agents.nodes.data_understanding import data_understanding_node
from agents.nodes.eda_engine import eda_engine_node
from agents.nodes.insights_generator import generate_insights_node
from agents.nodes.reporter import report_node
from agents.nodes.visualizer import visualization_node
from agents.state import AnalystState


def create_workflow() -> StateGraph:
    workflow = StateGraph(AnalystState)

    workflow.add_node("data_understanding", data_understanding_node)
    workflow.add_node("eda_engine", eda_engine_node)
    workflow.add_node("analysis_agent", analysis_agent_node)
    workflow.add_node("generate_insights", generate_insights_node)
    workflow.add_node("visualization", visualization_node)
    workflow.add_node("report", report_node)

    workflow.set_entry_point("data_understanding")
    workflow.add_edge("data_understanding", "eda_engine")
    workflow.add_edge("eda_engine", "analysis_agent")
    workflow.add_edge("analysis_agent", "generate_insights")
    workflow.add_edge("generate_insights", "visualization")
    workflow.add_edge("visualization", "report")
    workflow.add_edge("report", END)

    return workflow


workflow = create_workflow()
app = workflow.compile()
