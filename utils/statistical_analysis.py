"""Statistical tests and trend analysis with defensive guards."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from utils.data_profiling import (
    analysis_numeric_columns,
    categorical_columns,
    coerce_datetimes,
    datetime_columns,
    numeric_columns,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _safe_shapiro(series: pd.Series) -> tuple[float, float] | None:
    values = series.dropna()
    if len(values) < 8 or values.nunique() <= 1:
        return None
    if len(values) > 5000:
        values = values.sample(5000, random_state=42)
    try:
        stat, p = stats.shapiro(values)
        return float(stat), float(p)
    except Exception:
        return None


def statistical_tests_dict(df: pd.DataFrame) -> dict:
    numeric = analysis_numeric_columns(df)
    categorical = categorical_columns(df)
    result: dict[str, Any] = {"normality": [], "correlations": [], "associations": []}

    for col in numeric[:6]:
        shapiro = _safe_shapiro(df[col])
        if shapiro is None:
            continue
        stat, p = shapiro
        result["normality"].append(
            {
                "column": col,
                "statistic": round(stat, 4),
                "p_value": round(p, 6),
                "normal": p > 0.05,
            }
        )

    if len(numeric) > 1:
        corr = df[numeric].corr(numeric_only=True)
        for i, col_a in enumerate(corr.columns):
            for col_b in corr.columns[i + 1 :]:
                value = corr.loc[col_a, col_b]
                if pd.notna(value) and abs(value) >= 0.5:
                    result["correlations"].append(
                        {
                            "a": col_a,
                            "b": col_b,
                            "r": round(float(value), 4),
                            "strength": "strong" if abs(value) >= 0.7 else "moderate",
                        }
                    )
        result["correlations"].sort(key=lambda x: abs(x["r"]), reverse=True)

    if len(categorical) >= 2:
        for i, col_a in enumerate(categorical[:4]):
            for col_b in categorical[i + 1 : 4]:
                table = pd.crosstab(df[col_a], df[col_b])
                if table.shape[0] < 2 or table.shape[1] < 2 or table.size == 0:
                    continue
                try:
                    chi2, p, dof, _ = stats.chi2_contingency(table)
                except Exception:
                    continue
                result["associations"].append(
                    {
                        "a": col_a,
                        "b": col_b,
                        "chi2": round(float(chi2), 4),
                        "p_value": round(float(p), 6),
                        "significant": p < 0.05,
                    }
                )
    return result


def perform_statistical_tests(df: pd.DataFrame, query: str = "") -> str:
    data = statistical_tests_dict(df)
    lines: list[str] = []

    if data["normality"]:
        lines.append("### Normality tests (Shapiro-Wilk)")
        for row in data["normality"]:
            verdict = "normally distributed" if row["normal"] else "not normally distributed"
            lines.append(f"- {row['column']}: {verdict} (p={row['p_value']:.4f})")

    if data["correlations"]:
        lines.append("\n### Significant correlations (|r| >= 0.5)")
        for row in data["correlations"][:8]:
            lines.append(f"- {row['a']} <-> {row['b']}: r={row['r']:.3f} ({row['strength']})")

    if data["associations"]:
        lines.append("\n### Categorical associations (chi-square)")
        for row in data["associations"]:
            verdict = "significantly associated" if row["significant"] else "not significantly associated"
            lines.append(
                f"- {row['a']} vs {row['b']}: {verdict} "
                f"(chi2={row['chi2']:.2f}, p={row['p_value']:.4f})"
            )

    return "\n".join(lines) if lines else "No statistical tests were applicable to this dataset."


def trend_summary(df: pd.DataFrame, value_column: str | None = None) -> dict:
    """Return a structured trend summary for the first date + numeric pair.

    When the data spans more than one month we aggregate to monthly totals
    before measuring change and fitting the trend.  Comparing raw first/last
    observations is misleading when months contain different numbers of orders.
    """
    data = coerce_datetimes(df)
    dates = datetime_columns(data)
    numeric = numeric_columns(data)
    if not dates or not numeric:
        return {}

    date_col = dates[0]
    value_col = value_column if value_column in numeric else numeric[0]
    frame = data[[date_col, value_col]].dropna().sort_values(date_col)
    if len(frame) < 3:
        return {}

    monthly: list[dict] = []
    series = frame.set_index(date_col)[value_col]
    granularity = "observation"
    try:
        monthly_series = series.resample("MS").sum().dropna()
        if len(monthly_series) >= 2:
            series = monthly_series
            granularity = "monthly"
            monthly = [
                {"period": idx.strftime("%Y-%m"), "value": round(float(val), 2)}
                for idx, val in monthly_series.items()
            ]
    except Exception:
        pass

    first, last = float(series.iloc[0]), float(series.iloc[-1])
    change_pct = ((last - first) / first * 100) if first else None

    x = np.arange(len(series))
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, series.values)
    direction = "upward" if slope > 0 else "downward" if slope < 0 else "flat"

    return {
        "date_column": date_col,
        "value_column": value_col,
        "granularity": granularity,
        "start": str(frame[date_col].iloc[0].date()),
        "end": str(frame[date_col].iloc[-1].date()),
        "first_period": str(series.index[0])[:10],
        "last_period": str(series.index[-1])[:10],
        "first_value": round(first, 2),
        "last_value": round(last, 2),
        "change_pct": round(change_pct, 2) if change_pct is not None else None,
        "slope": round(float(slope), 6),
        "r_squared": round(float(r_value**2), 4),
        "p_value": round(float(p_value), 6),
        "direction": direction,
        "monthly": monthly,
    }


def analyze_trends(df: pd.DataFrame, value_column: str | None = None) -> str:
    summary = trend_summary(df, value_column)
    if not summary:
        return "No time-series data detected (need a date column and a numeric column)."

    lines = [
        "### Time-series analysis",
        f"- Date column: {summary['date_column']} ({summary['start']} to {summary['end']})",
        f"- Metric: {summary['value_column']} ({summary['granularity']} totals)",
        f"- Direction: {summary['direction']} (slope={summary['slope']}, R²={summary['r_squared']})",
    ]
    if summary["change_pct"] is not None:
        lines.append(f"- First-to-last change: {summary['change_pct']:+.1f}%")
    if summary["monthly"]:
        peak = max(summary["monthly"], key=lambda r: r["value"])
        trough = min(summary["monthly"], key=lambda r: r["value"])
        lines.append(f"- Peak month: {peak['period']} ({peak['value']:,.2f})")
        lines.append(f"- Lowest month: {trough['period']} ({trough['value']:,.2f})")
    return "\n".join(lines)
