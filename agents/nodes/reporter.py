from __future__ import annotations

import time
import uuid

from agents.state import AnalystState
from utils.report import generate_html_report


def report_node(state: AnalystState) -> dict:
    """Render the HTML report and return its path."""
    started = time.perf_counter()
    report_id = uuid.uuid4().hex[:12]
    path = generate_html_report(dict(state), report_id)

    timings = dict(state.get("timings") or {})
    timings["report"] = round(time.perf_counter() - started, 3)

    return {
        "final_report": path,
        "report_id": report_id,
        "timings": timings,
    }
