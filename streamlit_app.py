"""Streamlit client for the Data Analyst AI Agent.

The FastAPI backend is started automatically by ``run.py`` (the single
entrypoint).  For local development you can also start it separately with
``python app.py`` and then run ``streamlit run streamlit_app.py``.

The sidebar lets you point the agent at any OpenAI-compatible endpoint: enter
an API key and base URL, click **Detect models**, pick a model, and every
analysis in this session uses it.  Leave the fields blank to use the model
configured on the server.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
API = f"{BACKEND_URL}/api/v1"

SAMPLE_REPORTS_DIR = Path(__file__).resolve().parent / "Sample_reports"


def sample_reports() -> dict[str, Path]:
    """Pre-generated HTML reports shipped with the app (no API key needed)."""
    if not SAMPLE_REPORTS_DIR.is_dir():
        return {}
    return {
        path.stem.replace("_", " ").replace("-", " ").title(): path
        for path in sorted(SAMPLE_REPORTS_DIR.glob("*.html"))
    }

st.set_page_config(
    page_title="Data Analyst AI Agent",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; max-width: 1280px; }
      .hero {
        background: linear-gradient(120deg, #257de0 0%, #1757ac 100%);
        color: #fff; border-radius: 18px; padding: 26px 30px; margin-bottom: 22px;
      }
      .hero h1 { margin: 0; font-size: 30px; letter-spacing: -0.02em; }
      .hero p { margin: 8px 0 0; opacity: .9; }
      .insight {
        border: 1px solid #e7e7e7; border-radius: 12px; padding: 16px 18px;
        margin-bottom: 12px; background: #fcfcfd;
      }
      .insight h4 { margin: 0 0 8px; color: #1757ac; }
      .insight .meta { font-size: 12px; color: #666; margin-bottom: 8px; }
      .insight .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
      .insight .grid b { color: #666; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; }
      .insight .grid p { margin: 2px 0 0; font-size: 13px; }
      .pill { display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 99px; background: #eaf3fe; color: #1757ac; margin-right: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>◈ Data Analyst AI Agent</h1>
      <p>Upload a CSV · ask a question · get grounded insights, interactive charts and an evidence trail.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "result" not in st.session_state:
    st.session_state.result = None
if "eval_run" not in st.session_state:
    st.session_state.eval_run = None
if "llm_models" not in st.session_state:
    st.session_state.llm_models = []
if "sample_report" not in st.session_state:
    st.session_state.sample_report = None


def api_get(path: str):
    try:
        response = requests.get(f"{API}{path}", timeout=30)
        if response.status_code == 200:
            return response.json()
    except Exception:
        return None
    return None


def api_post_json(path: str, payload: dict, timeout: int = 60) -> dict:
    """POST JSON and always return a dict (``{"error": ...}`` on failure)."""
    try:
        response = requests.post(f"{API}{path}", json=payload, timeout=timeout)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    if response.status_code == 200:
        try:
            return response.json()
        except Exception:
            return {"error": "Backend returned invalid JSON."}
    try:
        detail = response.json().get("detail", response.text)
    except Exception:
        detail = response.text
    return {"error": f"HTTP {response.status_code}: {detail}"}


server_cfg = api_get("/config") or {}
if "llm_base_url" not in st.session_state:
    st.session_state.llm_base_url = (
        server_cfg.get("base_url") or "https://token.sensenova.ai/v1"
    )

# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    api_key = st.text_input(
        "API key",
        type="password",
        key="llm_api_key",
        help=(
            "Used only for this session and never stored. Leave blank to use the "
            "server's configured model, or for local endpoints that need no key."
        ),
    )
    base_url = st.text_input(
        "Base URL",
        key="llm_base_url",
        placeholder="https://api.openai.com/v1",
        help="Any OpenAI-compatible endpoint, e.g. https://api.openai.com/v1",
    )

    detect_col, test_col = st.columns(2)
    detect = detect_col.button("Detect models", use_container_width=True)
    test = test_col.button("Test model", use_container_width=True)

    if detect:
        if not base_url.strip():
            st.error("Enter a base URL first.")
        else:
            with st.spinner("Querying /models…"):
                payload = api_post_json(
                    "/llm/models",
                    {"api_key": api_key, "base_url": base_url},
                )
            if payload.get("models"):
                st.session_state.llm_models = payload["models"]
                st.success(f"Found {len(payload['models'])} models.")
            else:
                st.session_state.llm_models = []
                st.warning(
                    payload.get("error")
                    or "No models were listed. Enter the model id manually."
                )

    models = st.session_state.get("llm_models") or []
    if models:
        model = st.selectbox("Model", models, key="llm_model_select")
    else:
        model = st.text_input(
            "Model",
            key="llm_model_manual",
            placeholder="e.g. gpt-4o-mini",
            help="Click Detect models to populate this automatically.",
        )

    if test:
        if not (base_url.strip() and model.strip()):
            st.error("Enter a base URL and model first.")
        else:
            with st.spinner("Testing the endpoint…"):
                payload = api_post_json(
                    "/llm/verify",
                    {"api_key": api_key, "base_url": base_url, "model": model},
                )
            if payload.get("ok"):
                st.success(f"{model} responded: {payload.get('reply') or 'OK'}")
            else:
                st.error(payload.get("error") or "Verification failed.")

    using_override = bool(base_url.strip() and model.strip())
    if using_override:
        st.caption(f"Using **{model}** for this session.")
    else:
        st.caption(
            f"Using server default: **{server_cfg.get('model') or 'not configured'}**"
        )
    st.caption("Keys are sent only to your backend for this request and are never stored.")

    st.divider()
    st.header("Sample reports")
    st.caption("Pre-generated reports — no API key or CSV upload needed.")
    reports = sample_reports()
    if reports:
        for label, path in reports.items():
            if st.button(label, key=f"sidebar_sample_{path.stem}", use_container_width=True):
                st.session_state.sample_report = str(path)
                st.rerun()
    else:
        st.caption("No sample reports found in Sample_reports/.")

    st.divider()
    st.header("Dataset")
    uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    if uploaded:
        try:
            preview = pd.read_csv(uploaded, nrows=5, encoding="utf-8")
        except Exception:
            uploaded.seek(0)
            preview = pd.read_csv(uploaded, nrows=5, encoding="latin-1")
        st.caption(f"{uploaded.name} · {uploaded.size / 1024:.1f} KB")
        st.dataframe(preview, use_container_width=True, height=180)

    st.header("Question")
    query = st.text_area(
        "Ask in plain English",
        placeholder="Which product line generates the most revenue?",
        height=90,
    )
    run = st.button("Run analysis", type="primary", use_container_width=True)
    st.caption("The agent calls tools; expect 30–90 seconds.")

    if server_cfg:
        st.divider()
        st.caption(f"Server provider: **{server_cfg.get('provider')}**")
        st.caption(f"Server model: `{server_cfg.get('model')}`")
        st.caption(f"MCP: {'on' if server_cfg.get('mcp_enabled') else 'off'}")
        st.caption(f"Langfuse: {'on' if server_cfg.get('langfuse_enabled') else 'off'}")

# ------------------------------------------------------------------- analysis
if run:
    if not uploaded:
        st.error("Upload a CSV first.")
    elif not query.strip():
        st.error("Enter a question first.")
    else:
        # If a key + base URL were supplied without a model, recognise one.
        if base_url.strip() and not model.strip():
            with st.spinner("Detecting a model…"):
                payload = api_post_json(
                    "/llm/models",
                    {"api_key": api_key, "base_url": base_url},
                )
            detected = payload.get("models") or []
            if detected:
                st.session_state.llm_models = detected
                model = detected[0]
                st.info(f"Detected model: `{model}`")
            else:
                st.warning(
                    payload.get("error")
                    or "Could not detect a model; using the server default."
                )

        using_override = bool(base_url.strip() and model.strip())
        form_data = {"user_query": query.strip()}
        if using_override:
            form_data.update(
                {
                    "llm_api_key": api_key.strip(),
                    "llm_base_url": base_url.strip(),
                    "llm_model": model.strip(),
                }
            )

        with st.spinner("The agent is profiling, querying and synthesising…"):
            try:
                uploaded.seek(0)
                response = requests.post(
                    f"{API}/analyze",
                    files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                    data=form_data,
                    timeout=300,
                )
                if response.status_code == 200:
                    st.session_state.result = response.json()
                    st.session_state.sample_report = None
                else:
                    detail = response.json().get("detail", response.text)
                    st.error(f"Analysis failed ({response.status_code}): {detail}")
            except Exception as exc:
                st.error(f"Connection error: {exc}")

result = st.session_state.result

# ------------------------------------------------------------ sample reports
selected_sample = st.session_state.get("sample_report")
if selected_sample:
    sample_path = Path(selected_sample)
    if sample_path.is_file():
        st.subheader(sample_path.stem.replace("_", " ").replace("-", " ").title())
        st.caption("Pre-generated sample report — no API key, token or dataset required.")
        download_col, close_col = st.columns(2)
        download_col.download_button(
            "Download HTML report",
            data=sample_path.read_bytes(),
            file_name=sample_path.name,
            mime="text/html",
            use_container_width=True,
        )
        if close_col.button("Close sample report", use_container_width=True):
            st.session_state.sample_report = None
            st.rerun()
        components.html(
            sample_path.read_text(encoding="utf-8"),
            height=900,
            scrolling=True,
        )
        st.stop()
    st.session_state.sample_report = None

if not result:
    reports = sample_reports()
    if reports:
        st.subheader("Sample reports")
        st.caption(
            "Open a pre-generated report to see what the agent produces — "
            "no API key, token or CSV upload needed."
        )
        columns = st.columns(min(len(reports), 3))
        for index, (label, path) in enumerate(reports.items()):
            with columns[index % len(columns)]:
                st.markdown(f"**{label}**")
                st.caption(f"{path.stat().st_size / (1024 * 1024):.1f} MB · HTML")
                if st.button(
                    f"View {label}",
                    key=f"landing_sample_{path.stem}",
                    use_container_width=True,
                ):
                    st.session_state.sample_report = str(path)
                    st.rerun()
        st.divider()
    st.info("Upload a dataset and ask a question to begin.")
    st.stop()

insights = result.get("insights") or {}
quality = result.get("quality_breakdown") or {}

st.subheader(insights.get("headline") or "Analysis complete")
st.caption(
    f"Model: **{result.get('provider') or 'unknown'}** / `{result.get('model') or 'unknown'}`"
)

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Rows", f"{result.get('total_rows', 0):,}")
k2.metric("Columns", result.get("total_columns", 0))
k3.metric("Quality", f"{result.get('data_quality_score', 0) * 100:.0f}%")
k4.metric("Missing", f"{result.get('missing_count', 0):,}")
k5.metric("Execution", f"{result.get('execution_time', 0):.1f}s")
k6.metric("Tool calls", result.get("tool_call_count", 0))

tab_insights, tab_charts, tab_quality, tab_agent, tab_report, tab_evals = st.tabs(
    ["Insights", "Charts", "Data quality", "Agent trace", "Report", "Evals"]
)

with tab_insights:
    items = insights.get("insights") or []
    if not items:
        st.warning("No insights were generated. Check the agent trace.")
    for item in items:
        confidence = str(item.get("confidence", "medium")).lower()
        grounded = "verified" if item.get("grounded") else "review numbers"
        evidence = "".join(f"<li>{e}</li>" for e in item.get("evidence") or [])
        st.markdown(
            f"""
            <div class="insight">
              <h4>{item.get('title', 'Insight')}</h4>
              <div class="meta">
                <span class="pill">{confidence} confidence</span>
                <span class="pill">{grounded}</span>
              </div>
              <div class="grid">
                <div><b>What</b><p>{item.get('what', '')}</p></div>
                <div><b>Why</b><p>{item.get('why', '')}</p></div>
                <div><b>Impact</b><p>{item.get('impact', '')}</p></div>
                <div><b>Action</b><p>{item.get('action', '')}</p></div>
              </div>
              {f'<div class="meta" style="margin-top:10px"><b>Evidence</b><ul>{evidence}</ul></div>' if evidence else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )
    for caveat in insights.get("caveats") or []:
        st.warning(caveat)

with tab_charts:
    charts = result.get("charts") or []
    if not charts:
        st.info("No charts were generated.")
    for index in range(0, len(charts), 2):
        columns = st.columns(2)
        for offset, chart in enumerate(charts[index : index + 2]):
            with columns[offset]:
                figure = chart["figure"]["light"]
                fig = go.Figure(data=figure.get("data", []), layout=figure.get("layout", {}))
                fig.update_layout(height=340, margin=dict(l=40, r=20, t=30, b=40))
                st.plotly_chart(fig, use_container_width=True)
                st.caption(chart.get("insight", ""))

with tab_quality:
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Completeness", f"{quality.get('completeness', 0) * 100:.0f}%")
    q2.metric("Uniqueness", f"{quality.get('uniqueness', 0) * 100:.0f}%")
    q3.metric("Consistency", f"{quality.get('consistency', 0) * 100:.0f}%")
    q4.metric("Validity", f"{quality.get('validity', 0) * 100:.0f}%")
    st.markdown("**Missing values**")
    st.code(result.get("missing_info") or "No missing-value detail.")
    st.markdown("**Outliers**")
    st.code(result.get("outlier_info") or "No outlier detail.")
    st.markdown("**Statistical tests**")
    st.code(result.get("statistical_tests") or "No tests were applicable.")
    st.markdown("**Trend analysis**")
    st.code(result.get("trend_analysis") or "No time-series data detected.")

with tab_agent:
    st.markdown("**Agent answer**")
    st.write(result.get("agent_answer") or "No answer recorded.")
    trace = result.get("tool_trace") or []
    if trace:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "tool": item.get("tool"),
                        "arguments": str(item.get("args")),
                        "result": (item.get("result_preview") or "")[:300],
                    }
                    for item in trace
                ]
            ),
            use_container_width=True,
            height=260,
        )
    else:
        st.info("No tool calls recorded.")
    if result.get("trace_url"):
        st.markdown(f"[Open Langfuse trace]({result['trace_url']})")
    for error in result.get("errors") or []:
        st.warning(error)

with tab_report:
    report_id = result.get("report_id")
    if report_id:
        try:
            report = requests.get(f"{API}/analyze/report/{report_id}", timeout=30)
            if report.status_code == 200:
                st.download_button(
                    "Download HTML report",
                    data=report.content,
                    file_name=f"data-analyst-{report_id}.html",
                    mime="text/html",
                    use_container_width=True,
                )
                components.html(report.text, height=620, scrolling=True)
            else:
                st.error("Report not found.")
        except Exception as exc:
            st.error(f"Could not load report: {exc}")
    else:
        st.info("No report id returned.")

with tab_evals:
    st.caption(
        "Runs the golden cases against the sample dataset using the "
        "server-configured model."
    )
    limit = st.slider("Cases", 1, 7, 3)
    judge = st.checkbox("Use LLM judge")
    if st.button("Run evaluation"):
        try:
            started = requests.post(
                f"{API}/evals/run",
                json={"limit": limit, "judge": judge},
                timeout=30,
            ).json()
            st.session_state.eval_run = started.get("run_id")
        except Exception as exc:
            st.error(f"Could not start evaluation: {exc}")

    run_id = st.session_state.eval_run
    if run_id:
        placeholder = st.empty()
        job: dict = {}
        for _ in range(180):
            try:
                job = requests.get(f"{API}/evals/runs/{run_id}", timeout=30).json()
            except Exception:
                break
            progress = job.get("progress") or {}
            placeholder.info(f"Status: {job.get('status')} · {progress}")
            if job.get("status") in {"completed", "failed"}:
                break
            time.sleep(2)
        if job.get("status") == "completed":
            payload = job.get("result") or {}
            summary = payload.get("summary") or {}
            st.json(summary)
            rows = payload.get("cases") or []
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
        elif job.get("status") == "failed":
            st.error(job.get("error"))
