from typing import Dict, Any
from agents.state import AnalystState
from utils.visualization import generate_advanced_visualizations

def visualization_node(state: AnalystState) -> AnalystState:
    """Generate comprehensive visualizations"""
    plots = generate_advanced_visualizations(state["df"], state["user_query"])
    state["visualizations"] = plots
    return state