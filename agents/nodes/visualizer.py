from __future__ import annotations

import time

from agents.state import AnalystState
from utils.charts import build_charts


def visualization_node(state: AnalystState) -> dict:
    """Build the default chart set and merge any charts the agent requested."""
    started = time.perf_counter()
    charts = build_charts(
        state["df"],
        state.get("user_query", ""),
        state.get("facts") or {},
    )

    custom = state.get("charts") or []
    seen = {chart.get("id") for chart in custom}
    merged = list(custom) + [chart for chart in charts if chart.get("id") not in seen]

    timings = dict(state.get("timings") or {})
    timings["visualization"] = round(time.perf_counter() - started, 3)

    return {
        "charts": merged[:8],
        "visualizations": [],
        "timings": timings,
    }
