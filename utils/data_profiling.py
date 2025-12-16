import pandas as pd
import numpy as np
from scipy import stats 
from typing import Dict, Any

def detect_schema(df: pd.DataFrame) -> str:
    """Enhanced schema detection with more details"""
    buffer = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        nunique = df[col].nunique()
        sample_vals = df[col].dropna().head(3).tolist()
        
        if 'datetime' in dtype.lower() or df[col].dtype.name in ['datetime64[ns]']:
            dtype_label = 'datetime'
        elif pd.api.types.is_numeric_dtype(df[col]):
            dtype_label = f'numeric (range: {df[col].min():.2f} to {df[col].max():.2f})'
        else:
            unique_ratio = nunique / len(df)
            if unique_ratio < 0.05:
                dtype_label = f'categorical ({nunique} categories)'
            elif nunique == len(df):
                dtype_label = 'unique_id'
            else:
                dtype_label = 'text'
        
        buffer.append(f"- {col}: {dtype_label} | Sample: {sample_vals}")
    return "\n".join(buffer)

def advanced_missing_analysis(df: pd.DataFrame) -> str:
    """Detailed missing value analysis with patterns"""
    missing = df.isnull().sum()
    total = len(df)
    missing_pct = (missing / total * 100).round(2)
    
    result = []
    for col in df.columns:
        if missing[col] > 0:
            result.append(f"- {col}: {missing[col]} ({missing_pct[col]}%) missing")
            
            # Check if missing values have patterns
            if df[col].dtype in ['float64', 'int64']:
                missing_mask = df[col].isnull()
                if len(df) > 0:
                    # Are missing values clustered in time?
                    if any('date' in c.lower() or 'time' in c.lower() for c in df.columns):
                        result.append(f"  → Pattern analysis: may be related to data collection issues")
    
    if not result:
        return "✓ No missing values detected - excellent data quality!"
    
    return "\n".join(result)

def advanced_outlier_analysis(df: pd.DataFrame) -> str:
    """Multi-method outlier detection with severity levels"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outliers_info = []
    
    for col in numeric_cols:
        if df[col].std() == 0:
            continue
            
        # Method 1: IQR
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        iqr_outliers = df[(df[col] < lower) | (df[col] > upper)]
        
        # Method 2: Z-score
        z_scores = np.abs(stats.zscore(df[col].dropna()))
        z_outliers = len(z_scores[z_scores > 3])
        
        if len(iqr_outliers) > 0 or z_outliers > 0:
            severity = "🔴 Severe" if len(iqr_outliers) > len(df) * 0.1 else "🟡 Moderate"
            outliers_info.append(
                f"- {col}: {len(iqr_outliers)} IQR outliers, {z_outliers} extreme z-score outliers ({severity})"
            )
            
            # Add value ranges for context
            if len(iqr_outliers) > 0:
                outlier_vals = iqr_outliers[col]
                outliers_info.append(
                    f"  → Range: {outlier_vals.min():.2f} to {outlier_vals.max():.2f} "
                    f"(Normal range: {lower:.2f} to {upper:.2f})"
                )
    
    return "\n".join(outliers_info) if outliers_info else "✓ No significant outliers detected"

def compute_data_quality_score(df: pd.DataFrame) -> float:
    """Comprehensive data quality scoring"""
    scores = []
    
    # 1. Completeness (40%)
    total_cells = df.size
    missing_cells = df.isnull().sum().sum()
    completeness = 1 - (missing_cells / total_cells)
    scores.append(completeness * 0.4)
    
    # 2. Uniqueness (20%)
    uniqueness = df.nunique().mean() / len(df) if len(df) > 0 else 0
    scores.append(min(uniqueness, 1.0) * 0.2)
    
    # 3. Consistency (20%) - check for duplicate rows
    duplicates = df.duplicated().sum()
    consistency = 1 - (duplicates / len(df))
    scores.append(consistency * 0.2)
    
    # 4. Validity (20%) - check for reasonable numeric ranges
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        validity_scores = []
        for col in numeric_cols:
            # Check if there are infinite or extremely large values
            valid_ratio = (~df[col].isin([np.inf, -np.inf])).sum() / len(df)
            validity_scores.append(valid_ratio)
        validity = np.mean(validity_scores)
    else:
        validity = 1.0
    scores.append(validity * 0.2)
    
    return min(1.0, sum(scores))