"""Local MCP server exposing dataset tools over stdio.

Run directly for a smoke test:

    python mcp_servers/data_server.py

The FastAPI app spawns it automatically (see ``tools/mcp_client.py``).
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

# Make the project importable when the server is launched from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import duckdb
import pandas as pd
from mcp.server.fastmcp import FastMCP

from utils.data_profiling import (
    advanced_missing_analysis,
    advanced_outlier_analysis,
    coerce_datetimes,
    compute_quality_breakdown,
    dataset_overview,
    detect_schema,
)

mcp = FastMCP(
    "data-analyst",
    instructions=(
        "Tools for profiling and querying the dataset loaded into the analyst "
        "session. Call load_dataset first, then use the other tools."
    ),
)

_state: dict = {"df": None, "path": None}


def _df() -> pd.DataFrame:
    df = _state.get("df")
    if df is None:
        raise RuntimeError("No dataset loaded. Call load_dataset(path) first.")
    return df


def _read_csv(path: str) -> pd.DataFrame:
    raw = Path(path).read_bytes()
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252", "iso-8859-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_error = exc
            continue
    raise RuntimeError(f"Unable to read CSV: {last_error}")


def _format_frame(frame: pd.DataFrame, limit: int = 40) -> str:
    if frame is None or frame.empty:
        return "No rows returned."
    with pd.option_context("display.max_rows", limit, "display.max_columns", 30, "display.width", 160):
        return frame.head(limit).to_string()


@mcp.tool()
def load_dataset(path: str) -> str:
    """Load a CSV dataset from *path* into the MCP session."""
    df = coerce_datetimes(_read_csv(path))
    _state["df"] = df
    _state["path"] = path
    return f"Loaded {len(df):,} rows x {len(df.columns)} columns from {Path(path).name}."


@mcp.tool()
def dataset_profile() -> str:
    """Return schema, missing-value, outlier and quality summaries."""
    df = _df()
    quality = compute_quality_breakdown(df)
    overview = dataset_overview(df)
    return "\n".join(
        [
            f"Rows: {overview['rows']:,} | Columns: {overview['columns']}",
            f"Missing cells: {overview['missing_cells']:,} ({overview['missing_pct']}%)",
            f"Duplicate rows: {overview['duplicate_rows']:,}",
            f"Quality score: {quality['overall'] * 100:.1f}/100",
            "",
            "Schema:",
            detect_schema(df),
            "",
            "Missing values:",
            advanced_missing_analysis(df),
            "",
            "Outliers:",
            advanced_outlier_analysis(df),
        ]
    )


@mcp.tool()
def dataset_columns() -> str:
    """List every column with its dtype, missing count and unique count."""
    df = _df()
    rows = [
        f"- {col}: {df[col].dtype} | missing={int(df[col].isnull().sum())} | unique={int(df[col].nunique(dropna=True))}"
        for col in df.columns
    ]
    return "\n".join(rows)


@mcp.tool()
def dataset_sample(n: int = 5) -> str:
    """Return the first *n* rows as a text table."""
    return _format_frame(_df().head(max(1, min(n, 50))))


@mcp.tool()
def dataset_sql(sql: str) -> str:
    """Run a read-only DuckDB SQL query against the loaded dataset (table name: df)."""
    df = _df()
    statement = sql.strip().rstrip(";")
    lowered = statement.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        return "Only SELECT / WITH queries are allowed."
    if ";" in statement:
        return "Only a single SQL statement is allowed."
    blocked = (
        "insert", "update", "delete", "drop", "create", "alter", "attach",
        "copy", "install", "load", "pragma", "read_csv", "read_parquet",
        "read_json", "read_text", "glob", "httpfs",
    )
    if any(f" {word} " in f" {lowered} " for word in blocked):
        return "Query contains a blocked keyword."
    con = duckdb.connect()
    try:
        con.register("df", df)
        result = con.execute(statement).fetchdf()
        return _format_frame(result)
    except Exception as exc:
        return f"SQL error: {exc}"
    finally:
        con.close()


@mcp.tool()
def dataset_value_counts(column: str, top_n: int = 10) -> str:
    """Return the most common values in *column* with counts and shares."""
    df = _df()
    if column not in df.columns:
        return f"Unknown column '{column}'. Available: {', '.join(map(str, df.columns))}"
    counts = df[column].value_counts(dropna=True).head(max(1, min(top_n, 50)))
    total = int(counts.sum()) or 1
    lines = [f"{column} (top {len(counts)} of {df[column].nunique(dropna=True)}):"]
    for value, count in counts.items():
        lines.append(f"- {value}: {int(count):,} ({count / total * 100:.1f}%)")
    return "\n".join(lines)


@mcp.tool()
def dataset_group_summary(
    group_by: str, value_column: str, agg: str = "sum", top_n: int = 10
) -> str:
    """Group by *group_by* and aggregate *value_column* (sum/mean/median/count)."""
    df = _df()
    for col in (group_by, value_column):
        if col not in df.columns:
            return f"Unknown column '{col}'. Available: {', '.join(map(str, df.columns))}"
    agg = agg.lower()
    if agg not in {"sum", "mean", "median", "count", "min", "max"}:
        return "agg must be one of sum, mean, median, count, min, max."
    try:
        grouped = df.groupby(group_by, dropna=True)[value_column].agg(agg).sort_values(ascending=False)
    except Exception as exc:
        return f"Grouping failed: {exc}"
    total = float(grouped.sum()) or 1.0
    lines = [f"{agg}({value_column}) by {group_by}:"]
    for value, result in grouped.head(max(1, min(top_n, 50))).items():
        share = float(result) / total * 100 if agg in {"sum", "count"} else None
        suffix = f" ({share:.1f}%)" if share is not None else ""
        lines.append(f"- {value}: {float(result):,.2f}{suffix}")
    return "\n".join(lines)


@mcp.tool()
def dataset_time_series(date_column: str, value_column: str, freq: str = "MS") -> str:
    """Aggregate *value_column* over time using pandas frequency *freq* (e.g. MS, W, D)."""
    df = _df()
    for col in (date_column, value_column):
        if col not in df.columns:
            return f"Unknown column '{col}'. Available: {', '.join(map(str, df.columns))}"
    try:
        dates = pd.to_datetime(df[date_column], errors="coerce")
        frame = pd.DataFrame({date_column: dates, value_column: pd.to_numeric(df[value_column], errors="coerce")}).dropna()
        series = frame.set_index(date_column)[value_column].resample(freq).sum().dropna()
    except Exception as exc:
        return f"Time-series aggregation failed: {exc}"
    if series.empty:
        return "No time-series values produced."
    lines = [f"{value_column} by {freq}:"]
    for period, value in series.items():
        lines.append(f"- {period}: {float(value):,.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run(transport="stdio")
