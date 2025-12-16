# agents/nodes/code_executor.py
from typing import Dict, Any
import pandas as pd
import numpy as np
from scipy import stats
import warnings
import math
from datetime import datetime
warnings.filterwarnings('ignore')

from agents.state import AnalystState

def execute_code_node(state: AnalystState) -> AnalystState:
    """Safe code execution with error handling"""
    try:
        # Create a comprehensive execution environment with all common modules
        local_env = {
            # Core data science libraries
            "df": state["df"].copy(),
            "pd": pd,
            "np": np,
            "stats": stats,
            
            # Common statistical functions
            "shapiro": stats.shapiro,
            "chi2_contingency": stats.chi2_contingency,
            "zscore": stats.zscore,
            "ttest_ind": stats.ttest_ind,
            "f_oneway": stats.f_oneway,
            
            # Other useful modules
            "warnings": warnings,
            "math": math,
            "datetime": datetime,
            
            # Built-in functions that might be used
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
        }
        
        # Execute the analysis plan
        exec(state["analysis_plan"], {"__builtins__": {}}, local_env)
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
        
        # Fallback analysis with proper error handling
        df = state['df']
        try:
            output += "BASIC STATISTICS:\n" + "="*50 + "\n"
            output += df.describe().to_string() + "\n\n"
            
            # Try to identify relevant columns based on query
            query_lower = state['user_query'].lower()
            if 'sales' in query_lower or 'revenue' in query_lower:
                sales_cols = [col for col in df.columns if 'sales' in col.lower() or 'revenue' in col.lower()]
                if sales_cols:
                    output += f"\nSALES COLUMNS SUMMARY:\n{df[sales_cols].describe().to_string()}\n"
        except Exception as fallback_error:
            output += f"⚠️ Fallback analysis also failed: {str(fallback_error)}\n"
    
    # Truncate if too long
    if len(output) > 3000:
        output = output[:2997] + "...\n[Output truncated for brevity]"
    
    state["executed_code"] = state["analysis_plan"]
    state["code_output"] = output
    return state