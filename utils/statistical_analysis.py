# utils/statistical_analysis.py
import pandas as pd
import numpy as np
from scipy import stats  # ← Add this import

def perform_statistical_tests(df: pd.DataFrame, query: str) -> str:
    """Perform relevant statistical tests based on data"""
    tests = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Normality tests
    if len(numeric_cols) > 0:
        tests.append("### Normality Tests (Shapiro-Wilk)")
        for col in numeric_cols[:3]:
            if len(df[col].dropna()) > 3:
                stat, p_value = stats.shapiro(df[col].dropna()[:5000])  # Sample for large datasets
                dist_type = "normally distributed" if p_value > 0.05 else "not normally distributed"
                tests.append(f"- {col}: {dist_type} (p={p_value:.4f})")
    
    # Correlation significance
    if len(numeric_cols) > 1:
        tests.append("\n### Significant Correlations")
        corr_matrix = df[numeric_cols].corr()
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.5:
                    col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                    tests.append(f"- {col1} ↔ {col2}: {corr_val:.3f} ({'Strong' if abs(corr_val) > 0.7 else 'Moderate'})")
    
    # Chi-square test for categorical associations
    if len(cat_cols) >= 2:
        tests.append("\n### Categorical Associations (Chi-Square)")
        col1, col2 = cat_cols[0], cat_cols[1]
        contingency = pd.crosstab(df[col1], df[col2])
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
        assoc = "significantly associated" if p_value < 0.05 else "not significantly associated"
        tests.append(f"- {col1} vs {col2}: {assoc} (χ²={chi2:.2f}, p={p_value:.4f})")
    
    return "\n".join(tests) if tests else "No statistical tests performed"

def analyze_trends(df: pd.DataFrame) -> str:
    """Detect and analyze trends in time series data"""
    trends = []
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Try to find date columns
    if not datetime_cols:
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                try:
                    df[col] = pd.to_datetime(df[col])
                    datetime_cols.append(col)
                except:
                    pass
    
    if datetime_cols and numeric_cols:
        date_col = datetime_cols[0]
        df_sorted = df.sort_values(date_col)
        
        trends.append("### Time Series Analysis")
        
        for num_col in numeric_cols[:3]:
            # Calculate growth rate
            first_val = df_sorted[num_col].iloc[0]
            last_val = df_sorted[num_col].iloc[-1]
            if first_val != 0:
                growth_rate = ((last_val - first_val) / first_val) * 100
                trends.append(f"- {num_col}: {growth_rate:+.1f}% overall change")
            
            # Detect seasonality (simplified)
            if len(df_sorted) > 30:
                rolling_mean = df_sorted[num_col].rolling(window=7).mean()
                volatility = rolling_mean.std()
                trends.append(f"  → Volatility: {volatility:.2f}")
    
    return "\n".join(trends) if trends else "No time series data detected"