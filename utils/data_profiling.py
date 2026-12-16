"""Dataset profiling: schema, missingness, outliers, quality scoring."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

STRING_DTYPES = ("object", "category", "string", "str")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def coerce_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with likely date columns parsed.

    A column is parsed when its name hints at a date/time or when at least 80%
    of its non-null values parse successfully.  Numeric columns are never
    touched (so order ids and years stay numeric).
    """
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            continue
        if pd.api.types.is_numeric_dtype(series):
            continue
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue

        name_hint = any(k in str(col).lower() for k in ("date", "time", "month", "year", "day"))
        non_null = series.dropna()
        if non_null.empty:
            continue
        sample = non_null.head(200)
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            try:
                parsed = pd.to_datetime(sample, errors="coerce")
            except (TypeError, ValueError):
                continue
        ratio = float(parsed.notna().mean())
        if ratio >= 0.8 and (name_hint or ratio >= 0.95):
            try:
                out[col] = pd.to_datetime(series, errors="coerce", format="mixed")
            except (TypeError, ValueError):
                out[col] = pd.to_datetime(series, errors="coerce")
    return out


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


ID_HINTS = ("id", "number", "code", "key", "postal", "zip", "phone", "row")


def is_id_like(column: str, series: pd.Series) -> bool:
    """True for identifier columns that should not drive metrics/correlations."""
    name = str(column).lower()
    if any(hint in name for hint in ID_HINTS):
        # PRODUCTCODE is an identifier; ORDERLINE is a sequence number.
        return True
    non_null = series.dropna()
    if len(non_null) > 20 and non_null.nunique() / len(non_null) > 0.98:
        return True
    return False


def analysis_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Numeric columns worth analysing (excludes identifiers and constants)."""
    cols = []
    for col in numeric_columns(df):
        series = df[col]
        if is_id_like(col, series):
            continue
        if series.nunique(dropna=True) <= 1:
            continue
        cols.append(col)
    return cols


def categorical_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype):
            cols.append(c)
    return cols


def datetime_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "n/a"
    if isinstance(value, (np.integer, int)):
        return f"{int(value):,}"
    if isinstance(value, (np.floating, float)):
        return f"{float(value):,.{digits}f}"
    return str(value)


# --------------------------------------------------------------------------- #
# schema
# --------------------------------------------------------------------------- #
def detect_schema(df: pd.DataFrame) -> str:
    """Human-readable schema description used in prompts and reports."""
    lines: list[str] = []
    n = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        dtype = str(s.dtype)
        nunique = int(s.nunique(dropna=True))
        non_null = s.dropna()
        sample = [str(v) for v in non_null.head(3).tolist()]

        if pd.api.types.is_datetime64_any_dtype(s):
            label = "datetime"
            if not non_null.empty:
                label += f" (range: {non_null.min().date()} to {non_null.max().date()})"
        elif pd.api.types.is_bool_dtype(s):
            label = "boolean"
        elif pd.api.types.is_numeric_dtype(s):
            if non_null.empty:
                label = "numeric (all missing)"
            else:
                label = f"numeric (range: {_fmt(non_null.min())} to {_fmt(non_null.max())})"
        else:
            ratio = nunique / n
            if nunique <= 1:
                label = "constant"
            elif ratio < 0.05 or nunique <= 20:
                label = f"categorical ({nunique} categories)"
            elif nunique == n:
                label = "unique_id"
            else:
                label = f"text ({nunique} unique)"
        lines.append(f"- {col}: {label} | sample: {sample}")
    return "\n".join(lines)


def dataset_overview(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "numeric_columns": numeric_columns(df),
        "categorical_columns": categorical_columns(df),
        "datetime_columns": datetime_columns(df),
        "missing_cells": int(df.isnull().sum().sum()),
        "missing_pct": round(float(df.isnull().sum().sum()) / max(df.size, 1) * 100, 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1_048_576, 2),
    }


# --------------------------------------------------------------------------- #
# missing values
# --------------------------------------------------------------------------- #
def advanced_missing_analysis(df: pd.DataFrame) -> str:
    missing = df.isnull().sum()
    total = max(len(df), 1)
    rows: list[str] = []
    for col in df.columns:
        count = int(missing[col])
        if count == 0:
            continue
        pct = count / total * 100
        severity = "critical" if pct > 50 else "high" if pct > 20 else "moderate" if pct > 5 else "low"
        rows.append(f"- {col}: {count:,} ({pct:.2f}%) missing [{severity}]")
        if pct > 20:
            rows.append("  -> consider dropping the column or imputing with a documented strategy")
    if not rows:
        return "No missing values detected - excellent completeness."
    return "\n".join(rows)


# --------------------------------------------------------------------------- #
# outliers
# --------------------------------------------------------------------------- #
def advanced_outlier_analysis(df: pd.DataFrame) -> str:
    rows: list[str] = []
    for col in numeric_columns(df):
        series = df[col].dropna()
        if len(series) < 8 or series.std(ddof=0) == 0:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_count = int(((series < lower) | (series > upper)).sum())
        try:
            z = np.abs(stats.zscore(series, nan_policy="omit"))
            z_count = int((z > 3).sum())
        except Exception:
            z_count = 0
        if iqr_count or z_count:
            pct = iqr_count / len(series) * 100
            severity = "severe" if pct > 10 else "moderate" if pct > 2 else "low"
            rows.append(
                f"- {col}: {iqr_count:,} IQR outliers ({pct:.1f}%), "
                f"{z_count:,} extreme z-score outliers [{severity}]"
            )
            rows.append(
                f"  -> normal range {_fmt(lower)} to {_fmt(upper)}; "
                f"observed {_fmt(series.min())} to {_fmt(series.max())}"
            )
    return "\n".join(rows) if rows else "No significant outliers detected."


# --------------------------------------------------------------------------- #
# quality score
# --------------------------------------------------------------------------- #
def compute_quality_breakdown(df: pd.DataFrame) -> dict:
    total_cells = max(int(df.size), 1)
    missing_cells = int(df.isnull().sum().sum())
    completeness = 1 - missing_cells / total_cells

    n = max(len(df), 1)
    # Uniqueness = share of columns that actually carry information.  A column
    # with a single value adds no analytical value; repeated categories are
    # normal and must not be penalised.
    informative = [
        1.0 if df[col].nunique(dropna=True) > 1 else 0.0 for col in df.columns
    ]
    uniqueness = float(np.mean(informative)) if informative else 1.0

    duplicates = int(df.duplicated().sum())
    consistency = 1 - duplicates / n

    numeric_cols = numeric_columns(df)
    if numeric_cols:
        valid = []
        for col in numeric_cols:
            s = df[col]
            finite = np.isfinite(pd.to_numeric(s, errors="coerce").fillna(0)).mean()
            valid.append(float(finite))
        validity = float(np.mean(valid))
    else:
        validity = 1.0

    # A column that is entirely empty is a validity problem too.
    empty_cols = int((df.isnull().sum() == len(df)).sum())
    if empty_cols:
        validity *= max(0.0, 1 - empty_cols / max(len(df.columns), 1))

    overall = (
        completeness * 0.40
        + uniqueness * 0.20
        + consistency * 0.20
        + validity * 0.20
    )
    return {
        "completeness": round(float(completeness), 4),
        "uniqueness": round(float(uniqueness), 4),
        "consistency": round(float(consistency), 4),
        "validity": round(float(validity), 4),
        "overall": round(float(min(overall, 1.0)), 4),
    }


def compute_data_quality_score(df: pd.DataFrame) -> float:
    return compute_quality_breakdown(df)["overall"]
