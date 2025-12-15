from typing import Dict, Any
import pandas as pd
import numpy as np
from scipy import stats
from agents.state import AnalystState

def execute_code_node(state: AnalystState) -> AnalystState:
    """Safe code execution with error handling"""
    try:
        local_env = {"df": state["df"].copy(), "pd": pd, "np": np, "stats": stats}
        exec(state["analysis_plan"], {}, local_env)
        result = local_env.get("result", "Analysis completed successfully.")
        
        # Format output nicely
        if isinstance(result, pd.DataFrame):
            output = f"DataFrame Result:\n{result.to_string()}"
        elif isinstance(result, dict):
            output = "Analysis Results:\n" + "="*50 + "\n"
            for k, v in result.items():
                output += f"\n{k.upper()}:\n"
                if isinstance(v, pd.DataFrame):
                    output += v.to_string() + "\n"
                elif isinstance(v, pd.Series):
                    output += v.to_string() + "\n"
                elif isinstance(v, dict):
                    for k2, v2 in v.items():
                        output += f"  {k2}: {v2}\n"
                else:
                    output += f"{v}\n"
                output += "-"*50 + "\n"
        else:
            output = str(result)
            
    except Exception as e:
        output = f"⚠️ Execution Error: {str(e)}\n\n"
        output += "Performing basic analysis instead...\n\n"
        
        # Fallback analysis
        df = state['df']
        output += "BASIC STATISTICS:\n" + "="*50 + "\n"
        output += df.describe().to_string() + "\n\n"
        
        # Try to identify relevant columns based on query
        query_lower = state['user_query'].lower()
        if 'sales' in query_lower or 'revenue' in query_lower:
            sales_cols = [col for col in df.columns if 'sales' in col.lower() or 'revenue' in col.lower()]
            if sales_cols:
                output += f"\nSALES COLUMNS SUMMARY:\n{df[sales_cols].describe().to_string()}\n"
    
    # Truncate if too long
    if len(output) > 3000:
        output = output[:2997] + "...\n[Output truncated for brevity]"
    
    state["executed_code"] = state["analysis_plan"]
    state["code_output"] = output
    return state