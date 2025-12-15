import base64
import warnings
from io import BytesIO
from typing import List
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

def generate_advanced_visualizations(df: pd.DataFrame, query: str = "") -> List[str]:
    """Generate publication-quality visualizations"""
    plots = []
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    
    # 1. Distribution Analysis with KDE and Statistical Info
    for col in numeric_cols[:2]:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Main histogram with KDE
        sns.histplot(df[col].dropna(), kde=True, ax=ax, color='steelblue', alpha=0.6)
        
        # Add mean and median lines
        mean_val = df[col].mean()
        median_val = df[col].median()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
        ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
        
        ax.set_title(f'Distribution Analysis: {col}', fontsize=14, fontweight='bold')
        ax.set_xlabel(col, fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.legend()
        
        # Add text box with statistics
        stats_text = f'Std: {df[col].std():.2f}\nSkew: {df[col].skew():.2f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        buf.seek(0)
        plots.append(base64.b64encode(buf.read()).decode('utf-8'))
        plt.close()
    
    # 2. Enhanced Categorical Analysis with Percentage Labels
    if cat_cols:
        col = cat_cols[0]
        fig, ax = plt.subplots(figsize=(12, 6))
        
        value_counts = df[col].value_counts().head(10)
        bars = ax.bar(range(len(value_counts)), value_counts.values, color='coral', alpha=0.7)
        
        # Add percentage labels on bars
        total = value_counts.sum()
        for i, (bar, val) in enumerate(zip(bars, value_counts.values)):
            height = bar.get_height()
            pct = (val / total) * 100
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        ax.set_xticks(range(len(value_counts)))
        ax.set_xticklabels(value_counts.index, rotation=45, ha='right')
        ax.set_title(f'Top 10 Categories: {col}', fontsize=14, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        buf.seek(0)
        plots.append(base64.b64encode(buf.read()).decode('utf-8'))
        plt.close()
    
    # 3. Advanced Time Series with Trend Line
    if datetime_cols and numeric_cols:
        dt_col = datetime_cols[0]
        num_col = numeric_cols[0]
        
        fig, ax = plt.subplots(figsize=(14, 6))
        df_sorted = df.sort_values(dt_col)
        
        # Main line plot
        ax.plot(df_sorted[dt_col], df_sorted[num_col], 
                marker='o', markersize=3, linewidth=2, alpha=0.7, label='Actual')
        
        # Add trend line
        x_numeric = np.arange(len(df_sorted))
        z = np.polyfit(x_numeric, df_sorted[num_col].fillna(df_sorted[num_col].mean()), 1)
        p = np.poly1d(z)
        ax.plot(df_sorted[dt_col], p(x_numeric), 
                "r--", linewidth=2, alpha=0.8, label=f'Trend (slope={z[0]:.2f})')
        
        ax.set_title(f'Time Series Analysis: {num_col}', fontsize=14, fontweight='bold')
        ax.set_xlabel(dt_col, fontsize=12)
        ax.set_ylabel(num_col, fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        buf.seek(0)
        plots.append(base64.b64encode(buf.read()).decode('utf-8'))
        plt.close()
    
    # 4. Enhanced Correlation Heatmap with Annotations
    if len(numeric_cols) > 1:
        fig, ax = plt.subplots(figsize=(10, 8))
        corr = df[numeric_cols].corr()
        
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', 
                   cmap='RdYlGn', center=0, square=True, 
                   linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
        
        ax.set_title('Correlation Matrix (Lower Triangle)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        buf.seek(0)
        plots.append(base64.b64encode(buf.read()).decode('utf-8'))
        plt.close()
    
    # 5. Box Plot for Outlier Visualization
    if len(numeric_cols) >= 2:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        data_to_plot = [df[col].dropna() for col in numeric_cols[:5]]
        bp = ax.boxplot(data_to_plot, labels=numeric_cols[:5], patch_artist=True)
        
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
            patch.set_alpha(0.7)
        
        ax.set_title('Box Plot Analysis - Outlier Detection', fontsize=14, fontweight='bold')
        ax.set_ylabel('Values', fontsize=12)
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        buf.seek(0)
        plots.append(base64.b64encode(buf.read()).decode('utf-8'))
        plt.close()
    
    # 6. Scatter Plot Matrix for Multi-variate Analysis
    if len(numeric_cols) >= 3:
        from pandas.plotting import scatter_matrix
        
        fig, ax = plt.subplots(figsize=(12, 12))
        scatter_matrix(df[numeric_cols[:4]], alpha=0.5, figsize=(12, 12), 
                      diagonal='kde', ax=ax, color='purple')
        plt.suptitle('Scatter Plot Matrix - Multi-variate Analysis', 
                    fontsize=14, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        buf.seek(0)
        plots.append(base64.b64encode(buf.read()).decode('utf-8'))
        plt.close()
    
    return plots