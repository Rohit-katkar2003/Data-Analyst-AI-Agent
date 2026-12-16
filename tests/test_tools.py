from pathlib import Path

import pandas as pd

from tools.builtin import DataContext, build_builtin_tools
from utils.facts import build_fact_sheet

DATA = Path(__file__).resolve().parent.parent / "Data" / "sales_data_sample.csv"


def make_tools():
    df = pd.read_csv(DATA, encoding="latin-1")
    ctx = DataContext(df=df, query="Which product line generates the most revenue?", facts=build_fact_sheet(df, "q"))
    return {tool.name: tool for tool in build_builtin_tools(ctx)}, ctx


def test_run_pandas_blocks_imports():
    tools, _ = make_tools()
    output = tools["run_pandas"].invoke({"code": "import os\nresult = 1"})
    assert "Disallowed" in output


def test_run_pandas_blocks_dunder_access():
    tools, _ = make_tools()
    output = tools["run_pandas"].invoke({"code": "result = df.__class__"})
    assert "Disallowed" in output


def test_run_pandas_computes():
    tools, _ = make_tools()
    output = tools["run_pandas"].invoke({"code": "result = df['SALES'].sum()"})
    assert "10032628" in output


def test_sql_blocks_writes():
    tools, _ = make_tools()
    output = tools["sql_query"].invoke({"sql": "DELETE FROM df"})
    assert "Only SELECT" in output


def test_sql_select_works():
    tools, _ = make_tools()
    output = tools["sql_query"].invoke(
        {"sql": "SELECT PRODUCTLINE, SUM(SALES) AS revenue FROM df GROUP BY 1 ORDER BY 2 DESC LIMIT 1"}
    )
    assert "Classic Cars" in output


def test_group_summary():
    tools, _ = make_tools()
    output = tools["group_summary"].invoke(
        {"group_by": "PRODUCTLINE", "value_column": "SALES", "agg": "sum"}
    )
    assert "Classic Cars" in output
    assert "39.1%" in output


def test_create_chart_registers_chart():
    tools, ctx = make_tools()
    output = tools["create_chart"].invoke(
        {"chart_type": "bar", "x": "PRODUCTLINE", "y": "SALES", "title": "Revenue by line"}
    )
    assert "Created chart" in output
    assert len(ctx.charts) == 1
    assert ctx.charts[0]["figure"]["light"]["data"]
