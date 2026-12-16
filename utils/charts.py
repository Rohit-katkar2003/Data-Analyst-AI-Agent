"""Plotly chart builders.

Colours come from the validated categorical palette (fixed order, never
cycled), a single-hue blue sequential ramp, and a blue<->red diverging pair.
Every chart is built twice - once for the light surface and once for the dark
surface - so the UI can switch themes without recolouring series by hand.
"""
from __future__ import annotations

import base64
import json
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from utils.data_profiling import (
    analysis_numeric_columns,
    categorical_columns,
    coerce_datetimes,
    datetime_columns,
    numeric_columns,
)

# --------------------------------------------------------------------------- #
# palette (validated reference instance)
# --------------------------------------------------------------------------- #
PALETTE = {
    "light": {
        "surface": "#ffffff",
        "page": "#f9f9f9",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
        "sequential": ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
        "diverging": ["#1757ac", "#338ced", "#9dc8f7", "#efefef", "#f3a3a3", "#ec4647", "#a51f20"],
        "good": "#0aac23",
        "warning": "#fbb315",
        "critical": "#dc3c3d",
    },
    "dark": {
        "surface": "#191919",
        "page": "#0b0b0b",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
        "sequential": ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
        "diverging": ["#338ced", "#6aabf1", "#9dc8f7", "#383838", "#f3a3a3", "#eb6263", "#dc3c3d"],
        "good": "#0aac23",
        "warning": "#fbb315",
        "critical": "#dc3c3d",
    },
}

FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def _theme(theme: str) -> dict:
    return PALETTE["dark" if theme == "dark" else "light"]


def _layout(theme: str, *, height: int = 360, showlegend: bool = False) -> dict:
    c = _theme(theme)
    return dict(
        height=height,
        margin=dict(l=48, r=24, t=16, b=44),
        paper_bgcolor=c["surface"],
        plot_bgcolor=c["surface"],
        font=dict(family=FONT, color=c["text"], size=12),
        hoverlabel=dict(
            bgcolor=c["surface"],
            bordercolor=c["axis"],
            font=dict(family=FONT, color=c["text"], size=12),
        ),
        showlegend=showlegend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(color=c["muted"], size=11),
        ),
        xaxis=dict(
            gridcolor=c["grid"],
            zeroline=False,
            linecolor=c["axis"],
            tickfont=dict(color=c["muted"], size=11),
            title=dict(font=dict(color=c["muted"], size=11)),
        ),
        yaxis=dict(
            gridcolor=c["grid"],
            zeroline=False,
            linecolor=c["axis"],
            tickfont=dict(color=c["muted"], size=11),
            title=dict(font=dict(color=c["muted"], size=11)),
        ),
        bargap=0.35,
        hovermode="closest",
    )


_TYPED_ARRAY_DTYPES = {
    "i1": np.int8,
    "u1": np.uint8,
    "i2": np.int16,
    "u2": np.uint16,
    "i4": np.int32,
    "u4": np.uint32,
    "f4": np.float32,
    "f8": np.float64,
}


def _decode_typed_arrays(value: Any) -> Any:
    """Expand plotly's base64 typed-array specs into plain JSON lists.

    plotly>=6 serialises numpy arrays as ``{"dtype": "f8", "bdata": "..."}``.
    Older plotly releases (and plain ``go.Figure(data=...)`` reconstruction)
    reject that form, so the API always returns ordinary arrays.
    """
    if isinstance(value, dict):
        dtype = _TYPED_ARRAY_DTYPES.get(value.get("dtype"))
        if dtype is not None and "bdata" in value:
            array = np.frombuffer(base64.b64decode(value["bdata"]), dtype=dtype)
            shape = value.get("shape")
            if shape:
                array = array.reshape(tuple(int(part) for part in shape.split(",")))
            return array.tolist()
        return {key: _decode_typed_arrays(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_typed_arrays(item) for item in value]
    return value


def _fig_json(fig: go.Figure) -> dict:
    return _decode_typed_arrays(json.loads(pio.to_json(fig, validate=False)))


def _fmt(value: float, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "n/a"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def _short(text: str, limit: int = 22) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


# --------------------------------------------------------------------------- #
# individual charts
# --------------------------------------------------------------------------- #
def _trend_chart(data: pd.DataFrame, metric: str, date_col: str, theme: str) -> dict | None:
    frame = data[[date_col, metric]].dropna().sort_values(date_col)
    if len(frame) < 4:
        return None
    try:
        monthly = frame.set_index(date_col)[metric].resample("MS").sum().dropna()
    except Exception:
        return None
    if len(monthly) < 2:
        return None

    c = _theme(theme)
    x = [idx.strftime("%b %Y") for idx in monthly.index]
    y = [float(v) for v in monthly.values]

    # OLS trend line on the monthly series.
    idx = np.arange(len(y))
    slope, intercept = np.polyfit(idx, y, 1)
    trend = [slope * i + intercept for i in idx]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            name=metric,
            line=dict(color=c["series"][0], width=2),
            marker=dict(size=8, color=c["series"][0], line=dict(color=c["surface"], width=2)),
            hovertemplate="%{x}<br>" + metric + ": %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=trend,
            mode="lines",
            name="Trend",
            line=dict(color=c["series"][1], width=2, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig.update_layout(**_layout(theme, height=380, showlegend=True))
    fig.update_layout(margin=dict(l=56, r=24, t=16, b=72))
    # Thin the x-axis ticks so month labels never collide.
    step = max(1, len(x) // 8)
    tickvals = x[::step]
    ticktext = [label.replace(" ", " ") for label in tickvals]
    fig.update_xaxes(
        title_text=date_col,
        showgrid=False,
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        tickangle=0,
    )
    fig.update_yaxes(title_text=metric, tickformat="~s")

    peak_i = int(np.argmax(y))
    low_i = int(np.argmin(y))
    change = ((y[-1] - y[0]) / y[0] * 100) if y[0] else 0
    direction = "up" if change >= 0 else "down"
    insight = (
        f"Monthly {metric} moved {direction} {abs(change):.1f}% from {x[0]} to {x[-1]}. "
        f"Peak: {x[peak_i]} ({_fmt(y[peak_i])}); low: {x[low_i]} ({_fmt(y[low_i])})."
    )
    return {
        "id": "trend",
        "title": f"{metric} over time",
        "subtitle": f"Monthly totals by {date_col}",
        "category": "trends",
        "insight": insight,
        "figure": {"light": _fig_json(fig), "dark": _fig_json(_retheme(fig, theme, "dark"))},
    }


def _retheme(fig: go.Figure, current: str, target: str) -> go.Figure:
    """Return a copy of *fig* with the target theme's chrome and series colours."""
    if current == target:
        return fig
    src, dst = _theme(current), _theme(target)
    new = go.Figure(fig)
    new.update_layout(
        paper_bgcolor=dst["surface"],
        plot_bgcolor=dst["surface"],
        font=dict(family=FONT, color=dst["text"], size=12),
        hoverlabel=dict(bgcolor=dst["surface"], bordercolor=dst["axis"], font=dict(family=FONT, color=dst["text"], size=12)),
    )
    new.update_xaxes(gridcolor=dst["grid"], linecolor=dst["axis"], tickfont=dict(color=dst["muted"], size=11), title_font=dict(color=dst["muted"], size=11))
    new.update_yaxes(gridcolor=dst["grid"], linecolor=dst["axis"], tickfont=dict(color=dst["muted"], size=11), title_font=dict(color=dst["muted"], size=11))
    if new.layout.legend:
        new.update_layout(legend=dict(font=dict(color=dst["muted"], size=11)))

    # Recolour traces by their position in the categorical order.  Traces that
    # already carry a per-mark colour list (the status-coloured quality chart)
    # keep their own colours.
    for i, trace in enumerate(new.data):
        color = dst["series"][i % len(dst["series"])]
        if trace.type == "scatter":
            trace.line.color = color
            if trace.marker and trace.marker.size:
                trace.marker.color = color
                trace.marker.line.color = dst["surface"]
        elif trace.type == "bar":
            if not isinstance(trace.marker.color, (list, tuple)):
                trace.marker.color = color
            trace.marker.line.color = dst["surface"]
        elif trace.type == "heatmap":
            trace.colorscale = [
                [i / (len(dst["diverging"]) - 1), col] for i, col in enumerate(dst["diverging"])
            ]
    return new


def _top_dimension_chart(
    data: pd.DataFrame, metric: str, dim: str, theme: str
) -> dict | None:
    try:
        grouped = (
            data.groupby(dim, dropna=True)[metric]
            .sum()
            .sort_values(ascending=False)
            .head(8)
        )
    except Exception:
        return None
    if grouped.empty:
        return None
    total = float(grouped.sum()) or 1.0
    labels = [_short(i) for i in grouped.index][::-1]
    values = [float(v) for v in grouped.values][::-1]
    shares = [v / total * 100 for v in values]
    c = _theme(theme)

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=c["series"][0],
                cornerradius=4,
                line=dict(color=c["surface"], width=2),
            ),
            text=[f"{s:.1f}%" for s in shares],
            textposition="outside",
            textfont=dict(color=c["muted"], size=11),
            hovertemplate="%{y}<br>" + metric + ": %{x:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(**_layout(theme, height=max(320, 42 * len(labels) + 80)))
    fig.update_layout(margin=dict(l=150, r=36, t=16, b=44))
    fig.update_xaxes(
        title_text=metric,
        tickformat="~s",
        showgrid=True,
        range=[0, max(values) * 1.18 if values else 1],
    )
    fig.update_yaxes(title_text="", showgrid=False)
    leader = grouped.index[0]
    leader_share = float(grouped.iloc[0]) / total * 100
    insight = (
        f"{leader} leads {dim} with {_fmt(float(grouped.iloc[0]))} "
        f"({leader_share:.1f}% of the top {len(grouped)} groups)."
    )
    return {
        "id": f"dim_{dim}",
        "title": f"Top {dim} by {metric}",
        "subtitle": f"Ranked contribution, top {len(grouped)} of {data[dim].nunique()}",
        "category": "segments",
        "insight": insight,
        "figure": {"light": _fig_json(fig), "dark": _fig_json(_retheme(fig, theme, "dark"))},
    }


def _distribution_chart(data: pd.DataFrame, metric: str, theme: str) -> dict | None:
    series = pd.to_numeric(data[metric], errors="coerce").dropna()
    if len(series) < 5 or series.nunique() < 2:
        return None
    c = _theme(theme)
    fig = go.Figure(
        go.Histogram(
            x=series,
            nbinsx=min(40, max(10, int(np.sqrt(len(series))))),
            marker=dict(color=c["series"][0], line=dict(color=c["surface"], width=1)),
            opacity=0.9,
            hovertemplate="Range %{x}<br>Count %{y}<extra></extra>",
        )
    )
    mean, median = float(series.mean()), float(series.median())
    fig.add_vline(x=mean, line=dict(color=c["series"][1], width=2, dash="dash"))
    fig.add_vline(x=median, line=dict(color=c["series"][2], width=2, dash="dot"))
    fig.add_annotation(x=mean, y=1, yref="paper", text=f"Mean {_fmt(mean)}", showarrow=False, font=dict(color=c["series"][1], size=11), yshift=10)
    fig.add_annotation(x=median, y=1, yref="paper", text=f"Median {_fmt(median)}", showarrow=False, font=dict(color=c["series"][2], size=11), yshift=26)
    fig.update_layout(**_layout(theme, height=360))
    fig.update_xaxes(title_text=metric)
    fig.update_yaxes(title_text="Records")
    skew = float(series.skew()) if len(series) > 2 else 0.0
    shape = "right-skewed" if skew > 0.5 else "left-skewed" if skew < -0.5 else "roughly symmetric"
    insight = (
        f"{metric} is {shape} (skew {skew:.2f}); mean {_fmt(mean)} vs median {_fmt(median)}. "
        f"Values span {_fmt(float(series.min()))} to {_fmt(float(series.max()))}."
    )
    return {
        "id": "distribution",
        "title": f"Distribution of {metric}",
        "subtitle": "Histogram with mean and median markers",
        "category": "overview",
        "insight": insight,
        "figure": {"light": _fig_json(fig), "dark": _fig_json(_retheme(fig, theme, "dark"))},
    }


def _correlation_chart(data: pd.DataFrame, numeric: list[str], theme: str) -> dict | None:
    cols = numeric[:8]
    if len(cols) < 2:
        return None
    corr = data[cols].corr(numeric_only=True)
    if corr.empty:
        return None
    c = _theme(theme)
    z = corr.values.tolist()
    text = [[f"{v:.2f}" if pd.notna(v) else "" for v in row] for row in corr.values]
    # Mask the upper triangle so the reader scans one triangle only.
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            z[i][j] = None
            text[i][j] = ""

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[_short(c_) for c_ in cols],
            y=[_short(c_) for c_ in cols],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=10, color=c["text"]),
            colorscale=[[i / (len(c["diverging"]) - 1), col] for i, col in enumerate(c["diverging"])],
            zmid=0,
            zmin=-1,
            zmax=1,
            showscale=True,
            colorbar=dict(thickness=10, tickfont=dict(color=c["muted"], size=10), outlinewidth=0),
            hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(**_layout(theme, height=max(360, 46 * len(cols) + 80)))
    fig.update_xaxes(showgrid=False, tickangle=-35)
    fig.update_yaxes(showgrid=False, autorange="reversed")

    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            value = corr.loc[a, b]
            if pd.notna(value):
                pairs.append((abs(float(value)), float(value), a, b))
    pairs.sort(reverse=True)
    if pairs:
        _, r, a, b = pairs[0]
        insight = f"Strongest relationship: {a} and {b} (r={r:.2f})."
    else:
        insight = "No numeric relationships to compare."
    return {
        "id": "correlation",
        "title": "Correlation matrix",
        "subtitle": "Lower triangle, Pearson r (-1 to +1)",
        "category": "quality",
        "insight": insight,
        "figure": {"light": _fig_json(fig), "dark": _fig_json(_retheme(fig, theme, "dark"))},
    }


def _composition_chart(data: pd.DataFrame, dim: str, theme: str) -> dict | None:
    counts = data[dim].value_counts(dropna=True).head(8)
    if counts.empty or len(counts) < 2:
        return None
    total = int(counts.sum()) or 1
    labels = [_short(i) for i in counts.index][::-1]
    values = [int(v) for v in counts.values][::-1]
    shares = [v / total * 100 for v in values]
    c = _theme(theme)
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=c["series"][2], cornerradius=4, line=dict(color=c["surface"], width=2)),
            text=[f"{s:.1f}%" for s in shares],
            textposition="outside",
            textfont=dict(color=c["muted"], size=11),
            hovertemplate="%{y}<br>%{x:,} records<extra></extra>",
        )
    )
    fig.update_layout(**_layout(theme, height=max(300, 40 * len(labels) + 80)))
    fig.update_layout(margin=dict(l=150, r=36, t=16, b=44))
    fig.update_xaxes(
        title_text="Records",
        showgrid=True,
        range=[0, max(values) * 1.18 if values else 1],
    )
    fig.update_yaxes(title_text="", showgrid=False)
    leader = counts.index[0]
    insight = f"{leader} accounts for {shares[-1]:.1f}% of records in {dim}."
    return {
        "id": f"composition_{dim}",
        "title": f"Composition of {dim}",
        "subtitle": "Record counts, top 8 categories",
        "category": "segments",
        "insight": insight,
        "figure": {"light": _fig_json(fig), "dark": _fig_json(_retheme(fig, theme, "dark"))},
    }


def _scatter_chart(data: pd.DataFrame, a: str, b: str, theme: str) -> dict | None:
    frame = data[[a, b]].dropna()
    if len(frame) < 10:
        return None
    c = _theme(theme)
    fig = go.Figure(
        go.Scatter(
            x=frame[a],
            y=frame[b],
            mode="markers",
            marker=dict(size=8, color=c["series"][0], opacity=0.55, line=dict(color=c["surface"], width=1)),
            hovertemplate=f"{a}: %{{x:,.2f}}<br>{b}: %{{y:,.2f}}<extra></extra>",
        )
    )
    try:
        x = frame[a].astype(float).values
        y = frame[b].astype(float).values
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=slope * xs + intercept,
                mode="lines",
                name="Fit",
                line=dict(color=c["series"][1], width=2),
                hoverinfo="skip",
            )
        )
    except Exception:
        pass
    fig.update_layout(**_layout(theme, height=360, showlegend=False))
    fig.update_xaxes(title_text=a)
    fig.update_yaxes(title_text=b)
    r = float(frame[a].corr(frame[b]))
    strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
    insight = f"{a} and {b} show a {strength} {'positive' if r >= 0 else 'negative'} relationship (r={r:.2f})."
    return {
        "id": f"scatter_{a}_{b}",
        "title": f"{a} vs {b}",
        "subtitle": "Scatter with least-squares fit",
        "category": "quality",
        "insight": insight,
        "figure": {"light": _fig_json(fig), "dark": _fig_json(_retheme(fig, theme, "dark"))},
    }


def _quality_chart(quality: dict, theme: str) -> dict | None:
    if not quality:
        return None
    labels = ["Completeness", "Uniqueness", "Consistency", "Validity"]
    keys = ["completeness", "uniqueness", "consistency", "validity"]
    values = [round(float(quality.get(k, 0)) * 100, 1) for k in keys]
    c = _theme(theme)
    colors = [c["good"] if v >= 90 else c["warning"] if v >= 70 else c["critical"] for v in values]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=colors, cornerradius=4, line=dict(color=c["surface"], width=2)),
            text=[f"{v:.0f}%" for v in values],
            textposition="outside",
            textfont=dict(color=c["muted"], size=11),
            hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(**_layout(theme, height=320))
    fig.update_yaxes(title_text="Score (%)", range=[0, 108], showgrid=True)
    fig.update_xaxes(showgrid=False)
    weakest_i = int(np.argmin(values))
    insight = f"Weakest quality dimension: {labels[weakest_i]} at {values[weakest_i]:.0f}%."
    return {
        "id": "quality",
        "title": "Data quality dimensions",
        "subtitle": "Completeness, uniqueness, consistency, validity",
        "category": "quality",
        "insight": insight,
        "figure": {"light": _fig_json(fig), "dark": _fig_json(_retheme(fig, theme, "dark"))},
    }


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def build_charts(df: pd.DataFrame, query: str = "", facts: dict | None = None) -> list[dict]:
    """Build the chart set for a dataset.  Returns JSON-serialisable dicts."""
    data = coerce_datetimes(df)
    numeric = analysis_numeric_columns(data)
    categorical = categorical_columns(data)
    dates = datetime_columns(data)
    facts = facts or {}
    metric = facts.get("primary_metric") or (numeric[0] if numeric else None)
    dimensions = facts.get("dimensions") or categorical[:2]

    charts: list[dict] = []
    if metric and dates:
        chart = _trend_chart(data, metric, dates[0], "light")
        if chart:
            charts.append(chart)

    if metric and dimensions:
        chart = _top_dimension_chart(data, metric, dimensions[0], "light")
        if chart:
            charts.append(chart)

    if metric:
        chart = _distribution_chart(data, metric, "light")
        if chart:
            charts.append(chart)

    if len(numeric) >= 2:
        chart = _correlation_chart(data, numeric, "light")
        if chart:
            charts.append(chart)

    if dimensions:
        chart = _composition_chart(data, dimensions[0], "light")
        if chart:
            charts.append(chart)

    if len(numeric) >= 2 and metric:
        other = next((c for c in numeric if c != metric), None)
        if other:
            chart = _scatter_chart(data, metric, other, "light")
            if chart:
                charts.append(chart)

    chart = _quality_chart(facts.get("quality") or {}, "light")
    if chart:
        charts.append(chart)

    return charts[:7]


def build_custom_chart(
    df: pd.DataFrame,
    chart_type: str,
    x: str,
    y: str | None = None,
    title: str | None = None,
    agg: str = "sum",
    chart_id: str = "custom",
) -> dict | None:
    """Build a single chart requested by the agent's ``create_chart`` tool."""
    data = coerce_datetimes(df)
    chart_type = (chart_type or "bar").lower()
    if x not in data.columns:
        return None
    if y and y not in data.columns:
        return None

    c = _theme("light")
    fig: go.Figure | None = None
    subtitle = ""
    insight = ""

    if chart_type == "bar":
        if y:
            agg_fn = agg if agg in {"sum", "mean", "median", "count", "min", "max"} else "sum"
            grouped = data.groupby(x, dropna=True)[y].agg(agg_fn).sort_values(ascending=False).head(10)
            labels = [_short(i) for i in grouped.index][::-1]
            values = [float(v) for v in grouped.values][::-1]
            subtitle = f"{agg_fn}({y}) by {x}"
            fig = go.Figure(
                go.Bar(
                    x=values,
                    y=labels,
                    orientation="h",
                    marker=dict(color=c["series"][0], cornerradius=4, line=dict(color=c["surface"], width=2)),
                    hovertemplate="%{y}<br>%{x:,.2f}<extra></extra>",
                )
            )
            fig.update_layout(**_layout("light", height=max(320, 40 * len(labels) + 80)))
            fig.update_layout(margin=dict(l=150, r=36, t=16, b=44))
            fig.update_xaxes(
                title_text=f"{agg_fn}({y})",
                tickformat="~s",
                range=[0, max(values) * 1.18 if values else 1],
            )
            fig.update_yaxes(title_text="", showgrid=False)
            insight = f"Top {x} by {agg_fn}({y}): {grouped.index[0]} ({_fmt(float(grouped.iloc[0]))})."
        else:
            counts = data[x].value_counts(dropna=True).head(10)
            labels = [_short(i) for i in counts.index][::-1]
            values = [int(v) for v in counts.values][::-1]
            subtitle = f"Record counts by {x}"
            fig = go.Figure(
                go.Bar(
                    x=values,
                    y=labels,
                    orientation="h",
                    marker=dict(color=c["series"][0], cornerradius=4, line=dict(color=c["surface"], width=2)),
                    hovertemplate="%{y}<br>%{x:,}<extra></extra>",
                )
            )
            fig.update_layout(**_layout("light", height=max(320, 40 * len(labels) + 80)))
            fig.update_layout(margin=dict(l=150, r=36, t=16, b=44))
            fig.update_xaxes(title_text="Records", range=[0, max(values) * 1.18 if values else 1])
            fig.update_yaxes(title_text="", showgrid=False)
            insight = f"Most frequent {x}: {counts.index[0]} ({int(counts.iloc[0]):,} records)."

    elif chart_type == "line":
        if not y:
            return None
        frame = data[[x, y]].dropna().sort_values(x)
        if len(frame) < 2:
            return None
        fig = go.Figure(
            go.Scatter(
                x=frame[x],
                y=frame[y],
                mode="lines+markers",
                line=dict(color=c["series"][0], width=2),
                marker=dict(size=8, color=c["series"][0], line=dict(color=c["surface"], width=2)),
                hovertemplate=f"{x}: %{{x}}<br>{y}: %{{y:,.2f}}<extra></extra>",
            )
        )
        fig.update_layout(**_layout("light", height=360))
        fig.update_xaxes(title_text=x)
        fig.update_yaxes(title_text=y, tickformat="~s")
        subtitle = f"{y} over {x}"
        insight = f"{y} ranges from {_fmt(float(frame[y].min()))} to {_fmt(float(frame[y].max()))} across {len(frame):,} points."

    elif chart_type == "scatter":
        if not y:
            return None
        frame = data[[x, y]].dropna()
        if len(frame) < 3:
            return None
        fig = go.Figure(
            go.Scatter(
                x=frame[x],
                y=frame[y],
                mode="markers",
                marker=dict(size=8, color=c["series"][0], opacity=0.6, line=dict(color=c["surface"], width=1)),
                hovertemplate=f"{x}: %{{x:,.2f}}<br>{y}: %{{y:,.2f}}<extra></extra>",
            )
        )
        fig.update_layout(**_layout("light", height=360))
        fig.update_xaxes(title_text=x)
        fig.update_yaxes(title_text=y)
        subtitle = f"{y} vs {x}"
        r = float(frame[x].corr(frame[y]))
        insight = f"Correlation between {x} and {y}: r={r:.2f}."

    elif chart_type == "histogram":
        series = pd.to_numeric(data[x], errors="coerce").dropna()
        if len(series) < 3:
            return None
        fig = go.Figure(
            go.Histogram(
                x=series,
                nbinsx=min(40, max(10, int(np.sqrt(len(series))))),
                marker=dict(color=c["series"][0], line=dict(color=c["surface"], width=1)),
                hovertemplate="Range %{x}<br>Count %{y}<extra></extra>",
            )
        )
        fig.update_layout(**_layout("light", height=360))
        fig.update_xaxes(title_text=x)
        fig.update_yaxes(title_text="Records")
        subtitle = f"Distribution of {x}"
        insight = f"{x} median {_fmt(float(series.median()))}, mean {_fmt(float(series.mean()))}."

    elif chart_type == "box":
        if not y:
            return None
        if x and data[x].nunique(dropna=True) <= 8:
            groups = [g for _, g in data.groupby(x, dropna=True)]
            names = [str(k) for k, _ in data.groupby(x, dropna=True)]
            fig = go.Figure()
            for i, (name, group) in enumerate(zip(names, groups)):
                fig.add_trace(
                    go.Box(
                        y=pd.to_numeric(group[y], errors="coerce").dropna(),
                        name=_short(name),
                        marker_color=c["series"][i % len(c["series"])],
                        line=dict(width=2),
                        boxpoints="outliers",
                    )
                )
            fig.update_layout(**_layout("light", height=380, showlegend=False))
            fig.update_yaxes(title_text=y)
            subtitle = f"{y} by {x}"
            insight = f"Box plot of {y} across {len(names)} groups of {x}."
        else:
            fig = go.Figure(
                go.Box(
                    y=pd.to_numeric(data[y], errors="coerce").dropna(),
                    marker_color=c["series"][0],
                    line=dict(width=2),
                    boxpoints="outliers",
                )
            )
            fig.update_layout(**_layout("light", height=360))
            fig.update_yaxes(title_text=y)
            subtitle = f"Distribution and outliers of {y}"
            insight = f"Box plot of {y}."

    elif chart_type == "heatmap":
        numeric = analysis_numeric_columns(data)[:8]
        if len(numeric) < 2:
            return None
        corr = data[numeric].corr(numeric_only=True)
        z = corr.values.tolist()
        text = [[f"{v:.2f}" for v in row] for row in corr.values]
        for i in range(len(numeric)):
            for j in range(i + 1, len(numeric)):
                z[i][j] = None
                text[i][j] = ""
        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=[_short(n) for n in numeric],
                y=[_short(n) for n in numeric],
                text=text,
                texttemplate="%{text}",
                textfont=dict(size=10, color=c["text"]),
                colorscale=[[i / (len(c["diverging"]) - 1), col] for i, col in enumerate(c["diverging"])],
                zmid=0,
                zmin=-1,
                zmax=1,
                showscale=True,
                colorbar=dict(thickness=10, tickfont=dict(color=c["muted"], size=10), outlinewidth=0),
            )
        )
        fig.update_layout(**_layout("light", height=max(360, 46 * len(numeric) + 80)))
        fig.update_xaxes(showgrid=False, tickangle=-35)
        fig.update_yaxes(showgrid=False, autorange="reversed")
        subtitle = "Pearson correlation, lower triangle"
        insight = "Correlation matrix of the numeric columns."
    else:
        return None

    if fig is None:
        return None

    return {
        "id": chart_id,
        "title": title or f"{chart_type.title()} chart",
        "subtitle": subtitle,
        "category": "custom",
        "insight": insight,
        "figure": {"light": _fig_json(fig), "dark": _fig_json(_retheme(fig, "light", "dark"))},
    }


def charts_to_html(charts: list[dict], theme: str = "light") -> str:
    """Render charts as Plotly divs for the HTML report."""
    parts = []
    for index, chart in enumerate(charts):
        fig = go.Figure(chart["figure"][theme])
        fig.update_layout(autosize=True)
        # Embed Plotly.js once so the downloaded report works offline.
        include_js = True if index == 0 else False
        parts.append(
            f'<div class="chart-card"><h3>{chart["title"]}</h3>'
            f'<p class="chart-sub">{chart["subtitle"]}</p>'
            f'{pio.to_html(fig, include_plotlyjs=include_js, full_html=False, config={"displayModeBar": False, "responsive": True})}'
            f'<p class="chart-insight">{chart["insight"]}</p></div>'
        )
    return "\n".join(parts)
