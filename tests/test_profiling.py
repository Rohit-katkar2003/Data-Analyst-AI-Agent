from pathlib import Path

import pandas as pd

from utils.charts import build_charts
from utils.data_profiling import (
    coerce_datetimes,
    compute_quality_breakdown,
    dataset_overview,
)
from utils.facts import build_fact_sheet

DATA = Path(__file__).resolve().parent.parent / "Data" / "sales_data_sample.csv"


def load():
    return coerce_datetimes(pd.read_csv(DATA, encoding="latin-1"))


def test_datetime_parsing():
    df = load()
    datetime_cols = [c for c in df.columns if str(df[c].dtype).startswith("datetime")]
    assert "ORDERDATE" in datetime_cols


def test_quality_score_is_bounded():
    quality = compute_quality_breakdown(load())
    assert 0 <= quality["overall"] <= 1
    assert quality["completeness"] > 0.9
    assert quality["consistency"] == 1.0


def test_overview_counts():
    overview = dataset_overview(load())
    assert overview["rows"] == 2823
    assert overview["columns"] == 25
    assert overview["missing_cells"] == 5157


def test_fact_sheet_picks_metric_and_dimension():
    facts = build_fact_sheet(load(), "Which product line generates the most revenue?")
    assert facts["primary_metric"] == "SALES"
    assert facts["dimensions"][0] == "PRODUCTLINE"
    assert facts["group_breakdowns"][0]["top"][0]["value"] == "Classic Cars"
    assert facts["time"]["value_column"] == "SALES"
    assert facts["time"]["granularity"] == "monthly"


def test_charts_have_both_themes_and_insights():
    df = load()
    query = "Which product line generates the most revenue?"
    facts = build_fact_sheet(df, query)
    charts = build_charts(df, query, facts)
    assert len(charts) >= 5
    for chart in charts:
        assert "light" in chart["figure"]
        assert "dark" in chart["figure"]
        assert chart["insight"]
        assert chart["title"]
