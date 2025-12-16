# agents/nodes/eda_engine.py
from typing import Dict, Any
import pandas as pd
import numpy as np
from scipy import stats  # ← Add this import
from agents.state import AnalystState
from utils.statistical_analysis import perform_statistical_tests, analyze_trends

def eda_engine_node(state: AnalystState) -> AnalystState:
    """Deep exploratory data analysis"""
    df = state["df"]
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    
    summary = []
    summary.append("### 📊 Comprehensive Statistical Summary")
    
    if not numeric_cols.empty:
        desc = df[numeric_cols].describe()
        summary.append("\n" + str(desc))
        
        # Add percentiles
        summary.append("\n### Additional Percentiles")
        percentiles = df[numeric_cols].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        summary.append(str(percentiles))
    
    if not cat_cols.empty:
        summary.append("\n### 📑 Categorical Analysis")
        for col in cat_cols[:3]:
            vc = df[col].value_counts()
            summary.append(f"\n{col} (Top 5):\n{vc.head()}")
            summary.append(f"Unique values: {df[col].nunique()}, Mode: {df[col].mode()[0]}")
    
    # Statistical tests
    state["statistical_tests"] = perform_statistical_tests(df, state["user_query"])
    
    # Trend analysis
    state["trend_analysis"] = analyze_trends(df)
    
    summary.append("\n" + state["statistical_tests"])
    summary.append("\n" + state["trend_analysis"])
    
    state["eda_summary"] = "\n".join(summary)
    return state