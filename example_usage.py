"""Run one analysis from the command line (no web server needed)."""
from __future__ import annotations

import pandas as pd

from services.data_analyst import DataAnalystService


def main() -> None:
    dataset_path = "Data/sales_data_sample.csv"
    df = pd.read_csv(dataset_path, encoding="latin-1")
    query = "Which product line generates the most revenue, and why?"

    analyst = DataAnalystService()
    outcome = analyst.run_analysis(df, query, dataset_path=dataset_path)

    if not outcome.get("success"):
        print(f"Analysis failed: {outcome.get('error')}")
        return

    result = outcome["result"]
    insights = result.get("insights") or {}

    print("\n" + "=" * 78)
    print(insights.get("headline") or "Analysis complete")
    print("=" * 78)
    for index, item in enumerate(insights.get("insights") or [], 1):
        print(f"\n{index}. {item.get('title')}")
        print(f"   What:   {item.get('what')}")
        print(f"   Why:    {item.get('why')}")
        print(f"   Impact: {item.get('impact')}")
        print(f"   Action: {item.get('action')}")
        print(f"   Verified: {item.get('grounded')}  Confidence: {item.get('confidence')}")

    print("\n" + "-" * 78)
    print(f"Rows: {result.get('total_rows'):,} | Columns: {result.get('total_columns')}")
    print(f"Quality: {result.get('data_quality_score', 0) * 100:.1f}/100")
    print(f"Tool calls: {result.get('tool_call_count')} | Charts: {result.get('chart_count')}")
    print(f"Execution: {outcome.get('execution_time', 0):.1f}s")
    print(f"Report: {result.get('report_path')}")
    if result.get("trace_url"):
        print(f"Trace:  {result['trace_url']}")


if __name__ == "__main__":
    main()
