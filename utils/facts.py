"""Build a compact, verifiable fact sheet from a dataframe.

The fact sheet is the single source of truth handed to the LLM.  Insights are
later checked against it, which is what keeps the generated numbers honest.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from utils.data_profiling import (
    analysis_numeric_columns,
    categorical_columns,
    coerce_datetimes,
    compute_quality_breakdown,
    dataset_overview,
    datetime_columns,
    is_id_like,
    numeric_columns,
)
from utils.statistical_analysis import statistical_tests_dict, trend_summary

METRIC_HINTS = (
    "sales", "revenue", "amount", "total", "price", "profit", "cost", "value",
    "quantity", "qty", "units", "spend", "income", "margin", "score", "count",
)
DIMENSION_HINTS = (
    "product", "category", "line", "region", "country", "city", "state",
    "segment", "status", "channel", "customer", "deal", "size", "territory",
    "type", "group", "department", "team",
)


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(float(value), 4)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    return value


def _normalise(text: str) -> str:
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def _pick_metric(df: pd.DataFrame, query: str) -> str | None:
    numeric = analysis_numeric_columns(df)
    if not numeric:
        return None
    query_norm = _normalise(query)
    for col in numeric:
        if _normalise(col) in query_norm:
            return col
    for hint in METRIC_HINTS:
        for col in numeric:
            if hint in col.lower():
                return col
    # Fall back to the numeric column with the largest total magnitude.
    return max(numeric, key=lambda c: abs(float(df[c].sum(skipna=True) or 0)))


EXCLUDED_DIMENSION_HINTS = (
    "address", "phone", "postal", "zip", "contact", "firstname", "lastname",
    "email", "url", "code", "id", "number", "key",
)


def _pick_dimensions(df: pd.DataFrame, query: str, limit: int = 3) -> list[str]:
    categorical = categorical_columns(df)
    query_norm = _normalise(query)
    ranked: list[tuple[int, str]] = []
    for col in categorical:
        name = col.lower()
        nunique = df[col].nunique(dropna=True)
        missing_pct = float(df[col].isnull().mean())
        # Skip identifiers, free-text fields, near-empty columns and columns
        # with too many distinct values to read as a segment.
        if any(hint in name for hint in EXCLUDED_DIMENSION_HINTS):
            continue
        if nunique < 2 or nunique > 60 or missing_pct > 0.5:
            continue
        if is_id_like(col, df[col]):
            continue

        score = 0
        if _normalise(col) in query_norm:
            score += 100
        if any(h in name for h in DIMENSION_HINTS):
            score += 10
        if 2 <= nunique <= 15:
            score += 5
        if missing_pct == 0:
            score += 2
        ranked.append((score, col))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    return [col for _, col in ranked[:limit]]


def _numeric_summary(df: pd.DataFrame, cols: list[str]) -> dict:
    summary: dict[str, dict] = {}
    for col in cols[:10]:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        summary[col] = {
            "count": int(s.count()),
            "sum": round(float(s.sum()), 2),
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "std": round(float(s.std()), 2) if len(s) > 1 else 0.0,
            "missing": int(df[col].isnull().sum()),
        }
    return summary


def _categorical_summary(df: pd.DataFrame, cols: list[str]) -> dict:
    summary: dict[str, dict] = {}
    for col in cols[:8]:
        counts = df[col].value_counts(dropna=True)
        if counts.empty:
            continue
        total = int(counts.sum())
        top = [
            {
                "value": str(idx),
                "count": int(val),
                "share_pct": round(val / total * 100, 2),
            }
            for idx, val in counts.head(8).items()
        ]
        summary[col] = {
            "unique": int(df[col].nunique(dropna=True)),
            "top": top,
        }
    return summary


def _group_breakdowns(
    df: pd.DataFrame, metric: str | None, dimensions: list[str]
) -> list[dict]:
    if metric is None:
        return []
    breakdowns = []
    for dim in dimensions:
        try:
            grouped = (
                df.groupby(dim, dropna=True)[metric]
                .agg(["sum", "mean", "count"])
                .sort_values("sum", ascending=False)
            )
        except Exception:
            continue
        total = float(grouped["sum"].sum()) or 1.0
        rows = [
            {
                "value": str(idx),
                "sum": round(float(row["sum"]), 2),
                "mean": round(float(row["mean"]), 2),
                "count": int(row["count"]),
                "share_pct": round(float(row["sum"]) / total * 100, 2),
            }
            for idx, row in grouped.head(10).iterrows()
        ]
        top2_sum = round(sum(row["sum"] for row in rows[:2]), 2)
        top3_sum = round(sum(row["sum"] for row in rows[:3]), 2)
        breakdowns.append(
            {
                "dimension": dim,
                "metric": metric,
                "total": round(total, 2),
                "top": rows,
                "top_share_pct": rows[0]["share_pct"] if rows else None,
                "top2_sum": top2_sum,
                "top2_share_pct": round(top2_sum / total * 100, 2),
                "top3_sum": top3_sum,
                "top3_share_pct": round(top3_sum / total * 100, 2),
            }
        )
    return breakdowns


def build_fact_sheet(df: pd.DataFrame, query: str = "") -> dict:
    data = coerce_datetimes(df)
    numeric = analysis_numeric_columns(data)
    categorical = categorical_columns(data)
    metric = _pick_metric(data, query)
    dimensions = _pick_dimensions(data, query)

    facts: dict[str, Any] = {
        "dataset": dataset_overview(data),
        "quality": compute_quality_breakdown(data),
        "primary_metric": metric,
        "dimensions": dimensions,
        "numeric_summary": _numeric_summary(data, numeric),
        "categorical_summary": _categorical_summary(data, categorical),
        "group_breakdowns": _group_breakdowns(data, metric, dimensions),
        "time": trend_summary(data, metric),
        "statistics": statistical_tests_dict(data),
        "columns": [
            {
                "name": str(c),
                "dtype": str(data[c].dtype),
                "missing": int(data[c].isnull().sum()),
                "unique": int(data[c].nunique(dropna=True)),
            }
            for c in data.columns
        ],
    }
    return _clean(facts)


def compact_fact_sheet(facts: dict, max_chars: int = 6000) -> str:
    """A focused evidence pack for the insight prompt.

    Dumping the entire fact sheet makes reasoning models overthink and exhaust
    their token budget.  This keeps only the facts an executive summary needs.
    """
    compact = {
        "dataset": facts.get("dataset"),
        "quality": facts.get("quality"),
        "primary_metric": facts.get("primary_metric"),
        "numeric_summary": dict(list((facts.get("numeric_summary") or {}).items())[:4]),
        "top_groups": [
            {
                "dimension": item.get("dimension"),
                "metric": item.get("metric"),
                "total": item.get("total"),
                "top": (item.get("top") or [])[:5],
                "top2_sum": item.get("top2_sum"),
                "top2_share_pct": item.get("top2_share_pct"),
            }
            for item in (facts.get("group_breakdowns") or [])[:3]
        ],
        "time": {
            key: value
            for key, value in (facts.get("time") or {}).items()
            if key != "monthly"
        },
        "correlations": ((facts.get("statistics") or {}).get("correlations") or [])[:5],
    }
    text = json.dumps(compact, indent=1, ensure_ascii=False, default=str)
    if len(text) > max_chars:
        text = text[: max_chars - 20] + "\n... [truncated]"
    return text


def fact_sheet_to_prompt(facts: dict, max_chars: int = 12000) -> str:
    """Serialise the fact sheet compactly for an LLM prompt."""
    compact = {
        "dataset": facts.get("dataset"),
        "quality": facts.get("quality"),
        "primary_metric": facts.get("primary_metric"),
        "numeric_summary": facts.get("numeric_summary"),
        "categorical_summary": facts.get("categorical_summary"),
        "group_breakdowns": facts.get("group_breakdowns"),
        "time": facts.get("time"),
        "statistics": {
            "correlations": (facts.get("statistics") or {}).get("correlations", [])[:6],
            "associations": (facts.get("statistics") or {}).get("associations", [])[:4],
        },
    }
    text = json.dumps(compact, indent=2, ensure_ascii=False, default=str)
    if len(text) > max_chars:
        text = text[: max_chars - 20] + "\n... [truncated]"
    return text


def deterministic_insights(facts: dict) -> list[dict]:
    """Correct, data-derived insights used when the LLM is unavailable."""
    insights: list[dict] = []
    metric = facts.get("primary_metric")
    numeric = facts.get("numeric_summary") or {}
    quality = facts.get("quality") or {}
    breakdowns = facts.get("group_breakdowns") or []
    time_info = facts.get("time") or {}

    if metric and metric in numeric:
        stats = numeric[metric]
        insights.append(
            {
                "title": f"{metric} totals {stats['sum']:,.2f} across {stats['count']:,} records",
                "what": (
                    f"{metric} sums to {stats['sum']:,.2f} with a mean of {stats['mean']:,.2f} "
                    f"and a median of {stats['median']:,.2f}."
                ),
                "why": "This is the direct aggregate of the primary metric in the uploaded dataset.",
                "impact": "Sets the baseline against which every segment and time period should be judged.",
                "action": f"Track {metric} against this baseline in the next reporting cycle.",
                "confidence": "high",
                "evidence": [f"{metric}.sum={stats['sum']}", f"{metric}.mean={stats['mean']}"],
            }
        )

    for breakdown in breakdowns[:2]:
        top = breakdown.get("top") or []
        if not top:
            continue
        leader = top[0]
        insights.append(
            {
                "title": f"{leader['value']} leads {breakdown['dimension']} with {leader['share_pct']:.1f}% of {breakdown['metric']}",
                "what": (
                    f"{leader['value']} contributes {leader['sum']:,.2f} "
                    f"({leader['share_pct']:.1f}%) of total {breakdown['metric']}."
                ),
                "why": "Ranking the dimension by the primary metric shows where the value is concentrated.",
                "impact": "Concentration creates both a growth lever and a dependency risk.",
                "action": f"Protect the {leader['value']} position and test expansion in the next two segments.",
                "confidence": "high",
                "evidence": [
                    f"{breakdown['dimension']}={leader['value']}",
                    f"share={leader['share_pct']}%",
                ],
            }
        )

    if time_info.get("change_pct") is not None:
        direction = "increased" if time_info["change_pct"] >= 0 else "decreased"
        insights.append(
            {
                "title": f"{time_info['value_column']} {direction} {abs(time_info['change_pct']):.1f}% from first to last observation",
                "what": (
                    f"{time_info['value_column']} moved from {time_info['first_value']:,.2f} "
                    f"to {time_info['last_value']:,.2f} between {time_info['start']} and {time_info['end']}."
                ),
                "why": f"The fitted trend is {time_info['direction']} (R²={time_info['r_squared']}).",
                "impact": "Direction and momentum determine whether current targets remain realistic.",
                "action": "Review the drivers behind the latest periods before changing the forecast.",
                "confidence": "medium",
                "evidence": [f"change_pct={time_info['change_pct']}", f"r_squared={time_info['r_squared']}"],
            }
        )

    if quality.get("overall") is not None:
        insights.append(
            {
                "title": f"Data quality scores {quality['overall'] * 100:.0f}/100",
                "what": (
                    f"Completeness {quality['completeness'] * 100:.0f}%, uniqueness "
                    f"{quality['uniqueness'] * 100:.0f}%, consistency {quality['consistency'] * 100:.0f}%, "
                    f"validity {quality['validity'] * 100:.0f}%."
                ),
                "why": "Quality is scored from missing cells, duplicate rows, uniqueness and finite values.",
                "impact": "Low completeness or consistency weakens every downstream conclusion.",
                "action": "Fix the weakest dimension before using these results for high-stakes decisions.",
                "confidence": "high",
                "evidence": [f"overall={quality['overall']}"],
            }
        )

    return insights[:5]
