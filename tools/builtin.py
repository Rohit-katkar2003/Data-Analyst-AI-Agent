"""Built-in analysis tools exposed to the LLM.

Each tool closes over a :class:`DataContext`, so the model never has to pass the
dataframe around.  Code execution is AST-validated and runs with a restricted
builtin set; SQL is read-only DuckDB.
"""
from __future__ import annotations

import ast
import builtins
import math
from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from langchain_core.tools import BaseTool, tool
from scipy import stats

from utils.charts import build_custom_chart
from utils.data_profiling import (
    advanced_missing_analysis,
    advanced_outlier_analysis,
    analysis_numeric_columns,
    categorical_columns,
    coerce_datetimes,
    compute_quality_breakdown,
    dataset_overview,
    datetime_columns,
    detect_schema,
    numeric_columns,
)
from utils.statistical_analysis import trend_summary


@dataclass
class DataContext:
    df: pd.DataFrame
    query: str = ""
    facts: dict = field(default_factory=dict)
    charts: list[dict] = field(default_factory=list)
    tool_trace: list[dict] = field(default_factory=list)

    def record(self, name: str, args: dict, result: str) -> None:
        self.tool_trace.append(
            {
                "tool": name,
                "args": args,
                "result_preview": result[:600],
            }
        )


# --------------------------------------------------------------------------- #
# sandbox
# --------------------------------------------------------------------------- #
BLOCKED_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "dir", "help", "exit", "quit",
    "breakpoint", "memoryview", "object", "type", "super", "classmethod",
    "staticmethod", "property", "os", "sys", "subprocess", "socket", "shutil",
    "pathlib", "importlib", "builtins", "pickle", "ctypes", "inspect",
}
BLOCKED_ATTRS = {
    "__class__", "__subclasses__", "__globals__", "__builtins__", "__code__",
    "__closure__", "__mro__", "__bases__", "__dict__", "__getattribute__",
    "__reduce__", "__reduce_ex__", "__init_subclass__", "__loader__", "__spec__",
    "to_csv", "to_pickle", "to_sql", "to_excel", "to_parquet", "to_feather",
    "to_hdf", "to_clipboard", "to_json", "to_xml", "to_latex", "to_markdown",
}
BLOCKED_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith,
    ast.Await, ast.Yield, ast.YieldFrom, ast.ClassDef, ast.FunctionDef,
    ast.AsyncFunctionDef, ast.Delete, ast.While,
)
SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "len", "range", "min", "max", "sum", "abs", "round", "sorted", "list",
        "dict", "set", "tuple", "enumerate", "zip", "print", "str", "int",
        "float", "bool", "any", "all", "map", "filter", "reversed", "isinstance",
        "divmod", "pow", "repr", "format", "slice",
    )
}


def _validate_code(code: str) -> str | None:
    if len(code) > 5000:
        return "Code is too long (limit 5000 characters)."
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"Syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, BLOCKED_NODES):
            return f"Disallowed syntax: {type(node).__name__}."
        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            return f"Disallowed name: {node.id}."
        if isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTRS or node.attr.startswith("__"):
                return f"Disallowed attribute: {node.attr}."
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_NAMES:
                return f"Disallowed call: {node.func.id}."
    return None


def _format_result(result: Any, limit: int = 4000) -> str:
    if isinstance(result, pd.DataFrame):
        text = result.head(40).to_string()
    elif isinstance(result, pd.Series):
        text = result.head(40).to_string()
    elif isinstance(result, dict):
        lines = []
        for key, value in result.items():
            lines.append(f"{key}:")
            if isinstance(value, (pd.DataFrame, pd.Series)):
                lines.append(value.head(20).to_string())
            else:
                lines.append(str(value))
        text = "\n".join(lines)
    else:
        text = str(result)
    return text[:limit] + ("\n... [truncated]" if len(text) > limit else "")


def _require_columns(df: pd.DataFrame, *columns: str) -> str | None:
    for col in columns:
        if col and col not in df.columns:
            return f"Unknown column '{col}'. Available columns: {', '.join(map(str, df.columns))}"
    return None


# --------------------------------------------------------------------------- #
# tool factory
# --------------------------------------------------------------------------- #
def build_builtin_tools(ctx: DataContext) -> list[BaseTool]:
    df = ctx.df

    @tool
    def list_columns() -> str:
        """List every column in the dataset with dtype, missing count and unique count."""
        rows = [
            f"- {col}: {df[col].dtype} | missing={int(df[col].isnull().sum())} | unique={int(df[col].nunique(dropna=True))}"
            for col in df.columns
        ]
        result = "\n".join(rows)
        ctx.record("list_columns", {}, result)
        return result

    @tool
    def profile_dataset() -> str:
        """Profile the dataset: schema, missing values, outliers and the quality score."""
        quality = compute_quality_breakdown(df)
        overview = dataset_overview(df)
        result = "\n".join(
            [
                f"Rows: {overview['rows']:,} | Columns: {overview['columns']}",
                f"Missing cells: {overview['missing_cells']:,} ({overview['missing_pct']}%)",
                f"Duplicate rows: {overview['duplicate_rows']:,}",
                f"Quality score: {quality['overall'] * 100:.1f}/100 "
                f"(completeness {quality['completeness'] * 100:.0f}%, "
                f"uniqueness {quality['uniqueness'] * 100:.0f}%, "
                f"consistency {quality['consistency'] * 100:.0f}%, "
                f"validity {quality['validity'] * 100:.0f}%)",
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
        ctx.record("profile_dataset", {}, result)
        return result

    @tool
    def sample_rows(n: int = 5) -> str:
        """Return the first n rows of the dataset as a text table (n <= 50)."""
        n = max(1, min(int(n), 50))
        result = df.head(n).to_string()
        ctx.record("sample_rows", {"n": n}, result)
        return result

    @tool
    def run_pandas(code: str) -> str:
        """Execute pandas code against `df` and return the value assigned to `result`.

        The environment provides `df`, `pd`, `np`, and `stats`.  Example:
        `result = df.groupby('PRODUCTLINE')['SALES'].sum().sort_values(ascending=False).head()`
        """
        error = _validate_code(code)
        if error:
            ctx.record("run_pandas", {"code": code}, error)
            return error
        local_env: dict[str, Any] = {
            "df": df.copy(),
            "pd": pd,
            "np": np,
            "stats": stats,
            "result": None,
        }
        try:
            exec(compile(code, "<analysis>", "exec"), {"__builtins__": SAFE_BUILTINS}, local_env)
            result = local_env.get("result", "Code ran but did not assign `result`.")
            text = _format_result(result)
        except Exception as exc:
            text = f"Execution error: {type(exc).__name__}: {exc}"
        ctx.record("run_pandas", {"code": code}, text)
        return text

    @tool
    def sql_query(sql: str) -> str:
        """Run a read-only DuckDB SQL query against the dataset (table name: df).

        Only SELECT / WITH statements are allowed. Example:
        `SELECT PRODUCTLINE, SUM(SALES) AS revenue FROM df GROUP BY 1 ORDER BY 2 DESC LIMIT 5`
        """
        statement = sql.strip().rstrip(";")
        lowered = statement.lower()
        if not (lowered.startswith("select") or lowered.startswith("with")):
            result = "Only SELECT / WITH queries are allowed."
            ctx.record("sql_query", {"sql": sql}, result)
            return result
        if ";" in statement:
            result = "Only a single SQL statement is allowed."
            ctx.record("sql_query", {"sql": sql}, result)
            return result
        blocked = (
            "insert", "update", "delete", "drop", "create", "alter", "attach",
            "copy", "install", "load", "pragma", "read_csv", "read_parquet",
            "read_json", "read_text", "glob", "httpfs",
        )
        if any(f" {word} " in f" {lowered} " for word in blocked):
            result = "Query contains a blocked keyword."
            ctx.record("sql_query", {"sql": sql}, result)
            return result
        con = duckdb.connect()
        try:
            con.register("df", df)
            frame = con.execute(statement).fetchdf()
            result = _format_result(frame)
        except Exception as exc:
            result = f"SQL error: {exc}"
        finally:
            con.close()
        ctx.record("sql_query", {"sql": sql}, result)
        return result

    @tool
    def group_summary(group_by: str, value_column: str, agg: str = "sum", top_n: int = 10) -> str:
        """Group by a categorical column and aggregate a numeric column.

        agg is one of sum, mean, median, count, min, max.
        """
        error = _require_columns(df, group_by, value_column)
        if error:
            ctx.record("group_summary", {"group_by": group_by, "value_column": value_column}, error)
            return error
        agg = agg.lower()
        if agg not in {"sum", "mean", "median", "count", "min", "max"}:
            return "agg must be one of sum, mean, median, count, min, max."
        try:
            grouped = df.groupby(group_by, dropna=True)[value_column].agg(agg).sort_values(ascending=False)
        except Exception as exc:
            return f"Grouping failed: {exc}"
        total = float(grouped.sum()) or 1.0
        lines = [f"{agg}({value_column}) by {group_by}:"]
        for value, result in grouped.head(max(1, min(int(top_n), 50))).items():
            share = float(result) / total * 100 if agg in {"sum", "count"} else None
            suffix = f" ({share:.1f}%)" if share is not None else ""
            lines.append(f"- {value}: {float(result):,.2f}{suffix}")
        text = "\n".join(lines)
        ctx.record("group_summary", {"group_by": group_by, "value_column": value_column, "agg": agg}, text)
        return text

    @tool
    def correlation_analysis(columns: str = "") -> str:
        """Return the strongest numeric correlations. Pass comma-separated columns or leave blank for all."""
        numeric = analysis_numeric_columns(df)
        if columns.strip():
            requested = [c.strip() for c in columns.split(",") if c.strip()]
            missing = [c for c in requested if c not in df.columns]
            if missing:
                return f"Unknown columns: {', '.join(missing)}"
            numeric = [c for c in requested if c in numeric]
        if len(numeric) < 2:
            return "Need at least two numeric columns for correlation analysis."
        corr = df[numeric].corr(numeric_only=True)
        pairs = []
        for i, a in enumerate(corr.columns):
            for b in corr.columns[i + 1 :]:
                value = corr.loc[a, b]
                if pd.notna(value):
                    pairs.append((abs(float(value)), float(value), a, b))
        pairs.sort(reverse=True)
        lines = ["Strongest correlations (Pearson r):"]
        for _, r, a, b in pairs[:10]:
            strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
            lines.append(f"- {a} <-> {b}: r={r:.3f} ({strength})")
        text = "\n".join(lines)
        ctx.record("correlation_analysis", {"columns": columns}, text)
        return text

    @tool
    def time_series_analysis(date_column: str = "", value_column: str = "", freq: str = "MS") -> str:
        """Analyse a metric over time. Leave columns blank to auto-detect them."""
        data = coerce_datetimes(df)
        dates = datetime_columns(data)
        numeric = analysis_numeric_columns(data)
        date_column = date_column or (dates[0] if dates else "")
        value_column = value_column or (ctx.facts.get("primary_metric") or (numeric[0] if numeric else ""))
        error = _require_columns(data, date_column, value_column)
        if error:
            return error
        if not date_column:
            return "No date column found."
        summary = trend_summary(data, value_column)
        if not summary:
            return "Could not build a time series from those columns."
        lines = [
            f"Date column: {summary['date_column']} ({summary['start']} to {summary['end']})",
            f"Metric: {summary['value_column']}",
            f"Direction: {summary['direction']} (slope={summary['slope']}, R2={summary['r_squared']})",
        ]
        if summary["change_pct"] is not None:
            lines.append(f"First-to-last change: {summary['change_pct']:+.1f}%")
        if summary["monthly"]:
            lines.append("Monthly totals:")
            for row in summary["monthly"][-18:]:
                lines.append(f"- {row['period']}: {row['value']:,.2f}")
        text = "\n".join(lines)
        ctx.record("time_series_analysis", {"date_column": date_column, "value_column": value_column}, text)
        return text

    @tool
    def statistical_test(column: str, group_column: str = "") -> str:
        """Run a statistical test on a numeric column.

        With no group_column: Shapiro-Wilk normality + descriptive stats.
        With a group_column: t-test (2 groups) or one-way ANOVA (3+ groups).
        """
        error = _require_columns(df, column, group_column)
        if error:
            return error
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(series) < 3:
            return "Not enough numeric values for a test."
        lines = [f"{column}: n={len(series)}, mean={series.mean():,.2f}, median={series.median():,.2f}, std={series.std():,.2f}"]
        if not group_column:
            if series.nunique() > 1:
                stat, p = stats.shapiro(series.sample(min(len(series), 5000), random_state=42))
                lines.append(f"Shapiro-Wilk: W={stat:.4f}, p={p:.6f} -> {'normal' if p > 0.05 else 'not normal'}")
        else:
            groups = [g.dropna() for _, g in df.groupby(group_column, dropna=True)[column]]
            groups = [g for g in groups if len(g) >= 2]
            if len(groups) == 2:
                stat, p = stats.ttest_ind(groups[0], groups[1], equal_var=False)
                lines.append(f"Welch t-test: t={stat:.4f}, p={p:.6f} -> {'significant' if p < 0.05 else 'not significant'}")
            elif len(groups) >= 3:
                stat, p = stats.f_oneway(*groups)
                lines.append(f"One-way ANOVA: F={stat:.4f}, p={p:.6f} -> {'significant' if p < 0.05 else 'not significant'}")
            else:
                lines.append("Not enough groups for a test.")
        text = "\n".join(lines)
        ctx.record("statistical_test", {"column": column, "group_column": group_column}, text)
        return text

    @tool
    def create_chart(chart_type: str, x: str, y: str = "", title: str = "", agg: str = "sum") -> str:
        """Create a chart for the report.

        chart_type: bar, line, scatter, histogram, box, or heatmap.
        x: column for the x axis (or grouping column).
        y: numeric column for the y axis (required for line/scatter/box).
        """
        chart = build_custom_chart(
            df,
            chart_type=chart_type,
            x=x,
            y=y or None,
            title=title or None,
            agg=agg,
            chart_id=f"custom_{len(ctx.charts) + 1}",
        )
        if chart is None:
            result = "Could not build that chart. Check the chart_type and column names."
        else:
            ctx.charts.append(chart)
            result = f"Created chart '{chart['title']}' ({chart['subtitle']}). It will appear in the report."
        ctx.record("create_chart", {"chart_type": chart_type, "x": x, "y": y}, result)
        return result

    return [
        list_columns,
        profile_dataset,
        sample_rows,
        run_pandas,
        sql_query,
        group_summary,
        correlation_analysis,
        time_series_analysis,
        statistical_test,
        create_chart,
    ]
