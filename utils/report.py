"""Self-contained HTML report generation."""
from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

from core.config import BASE_DIR, settings
from utils.charts import charts_to_html


def _e(value) -> str:
    return html.escape(str(value if value is not None else ""))


def _pct(value, digits: int = 0) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "n/a"


def _meter(label: str, value: float) -> str:
    pct = max(0.0, min(float(value) * 100, 100))
    tone = "good" if pct >= 90 else "warn" if pct >= 70 else "bad"
    return f"""
      <div class="meter-row">
        <div class="meter-label"><span>{_e(label)}</span><span>{pct:.0f}%</span></div>
        <div class="meter-track"><div class="meter-fill {tone}" style="width:{pct:.1f}%"></div></div>
      </div>"""


def _insight_card(insight: dict, index: int) -> str:
    confidence = str(insight.get("confidence", "medium")).lower()
    grounded = insight.get("grounded")
    badge = (
        '<span class="badge ok">verified</span>'
        if grounded
        else '<span class="badge warn">review numbers</span>'
    )
    evidence = insight.get("evidence") or []
    evidence_html = ""
    if evidence:
        evidence_html = (
            '<div class="evidence"><strong>Evidence</strong><ul>'
            + "".join(f"<li>{_e(item)}</li>" for item in evidence)
            + "</ul></div>"
        )
    return f"""
    <article class="insight-card">
      <div class="insight-head">
        <span class="insight-index">{index:02d}</span>
        <h3>{_e(insight.get('title', 'Insight'))}</h3>
        <span class="badge {confidence}">{_e(confidence)} confidence</span>
        {badge}
      </div>
      <div class="insight-grid">
        <div><h4>What</h4><p>{_e(insight.get('what'))}</p></div>
        <div><h4>Why</h4><p>{_e(insight.get('why'))}</p></div>
        <div><h4>Impact</h4><p>{_e(insight.get('impact'))}</p></div>
        <div><h4>Action</h4><p>{_e(insight.get('action'))}</p></div>
      </div>
      {evidence_html}
    </article>"""


def _tool_rows(trace: list[dict]) -> str:
    if not trace:
        return '<tr><td colspan="3">No tool calls recorded.</td></tr>'
    rows = []
    for item in trace:
        args = item.get("args") or {}
        args_text = ", ".join(f"{k}={v}" for k, v in args.items())
        rows.append(
            "<tr>"
            f"<td><code>{_e(item.get('tool'))}</code></td>"
            f"<td>{_e(args_text)[:300]}</td>"
            f"<td><pre class=\"inline\">{_e(item.get('result_preview'))}</pre></td>"
            "</tr>"
        )
    return "".join(rows)


def generate_html_report(state: dict, report_id: str) -> str:
    """Write the report and return its path."""
    facts = state.get("facts") or {}
    quality = state.get("quality_breakdown") or {}
    insights = state.get("insights") or {}
    charts = state.get("charts") or []
    overview = facts.get("dataset") or {}
    timings = state.get("timings") or {}
    execution_time = sum(v for v in timings.values() if isinstance(v, (int, float)))

    insight_cards = "".join(
        _insight_card(item, i) for i, item in enumerate(insights.get("insights") or [], 1)
    )
    caveats = insights.get("caveats") or []
    caveat_html = ""
    if caveats:
        caveat_html = (
            '<div class="caveats"><strong>Caveats</strong><ul>'
            + "".join(f"<li>{_e(c)}</li>" for c in caveats)
            + "</ul></div>"
        )

    chart_html = charts_to_html(charts, "light") if charts else "<p>No charts were generated.</p>"
    meters = "".join(
        _meter(label, quality.get(key, 0))
        for label, key in (
            ("Completeness", "completeness"),
            ("Uniqueness", "uniqueness"),
            ("Consistency", "consistency"),
            ("Validity", "validity"),
        )
    )

    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    llm_config = state.get("llm_config") or {}
    provider = llm_config.get("provider") or settings.resolved_provider
    model = llm_config.get("model") or settings.active_model

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Data Analyst Report - {_e(state.get('user_query', ''))[:80]}</title>
<style>
  :root {{
    --surface:#ffffff; --page:#f6f7f9; --ink:#191919; --muted:#666666;
    --line:#e7e7e7; --accent:#257de0; --accent-soft:#eaf3fe;
    --good:#0aac23; --warn:#fbb315; --bad:#dc3c3d;
    --radius:14px; --shadow:0 1px 2px rgba(11,11,11,.06),0 8px 24px rgba(11,11,11,.05);
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--page); color:var(--ink);
    font-family:system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.55; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:32px 20px 64px; }}
  header.hero {{ background:var(--surface); border:1px solid var(--line); border-radius:var(--radius);
    padding:28px 32px; box-shadow:var(--shadow); margin-bottom:20px; }}
  .eyebrow {{ color:var(--accent); font-size:12px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }}
  h1 {{ margin:8px 0 6px; font-size:30px; letter-spacing:-.02em; }}
  .query {{ color:var(--muted); font-size:15px; }}
  .meta {{ display:flex; flex-wrap:wrap; gap:16px; margin-top:16px; color:var(--muted); font-size:12px; }}
  .meta code {{ color:var(--ink); }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin:20px 0; }}
  .kpi {{ background:var(--surface); border:1px solid var(--line); border-radius:var(--radius);
    padding:18px 20px; box-shadow:var(--shadow); }}
  .kpi .label {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.06em; }}
  .kpi .value {{ font-size:28px; font-weight:700; margin-top:6px; letter-spacing:-.02em; }}
  section {{ background:var(--surface); border:1px solid var(--line); border-radius:var(--radius);
    padding:26px 28px; box-shadow:var(--shadow); margin-bottom:20px; }}
  h2 {{ margin:0 0 6px; font-size:20px; letter-spacing:-.01em; }}
  .section-sub {{ color:var(--muted); font-size:13px; margin:0 0 18px; }}
  .meters {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px 26px; }}
  .meter-row {{ margin:4px 0; }}
  .meter-label {{ display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:6px; }}
  .meter-track {{ height:8px; border-radius:99px; background:#eef0f3; overflow:hidden; }}
  .meter-fill {{ height:100%; border-radius:99px; }}
  .meter-fill.good {{ background:var(--good); }}
  .meter-fill.warn {{ background:var(--warn); }}
  .meter-fill.bad {{ background:var(--bad); }}
  .insight-card {{ border:1px solid var(--line); border-radius:12px; padding:20px; margin:14px 0; background:#fcfcfd; }}
  .insight-head {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; }}
  .insight-index {{ font-size:12px; font-weight:700; color:var(--accent); background:var(--accent-soft);
    border-radius:6px; padding:3px 7px; }}
  .insight-head h3 {{ margin:0; font-size:17px; flex:1 1 320px; }}
  .insight-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:14px; margin-top:14px; }}
  .insight-grid h4 {{ margin:0 0 4px; font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); }}
  .insight-grid p {{ margin:0; font-size:14px; }}
  .badge {{ font-size:11px; font-weight:600; border-radius:99px; padding:3px 9px; border:1px solid var(--line); }}
  .badge.high {{ background:#e8f8ec; color:#0a6b1a; border-color:#bfe8c8; }}
  .badge.medium {{ background:#fff7e0; color:#7a5600; border-color:#f3dfa4; }}
  .badge.low {{ background:#fdecec; color:#8f1d1e; border-color:#f3c2c2; }}
  .badge.ok {{ background:#e8f8ec; color:#0a6b1a; border-color:#bfe8c8; }}
  .badge.warn {{ background:#fff7e0; color:#7a5600; border-color:#f3dfa4; }}
  .evidence {{ margin-top:12px; font-size:12px; color:var(--muted); }}
  .evidence ul {{ margin:6px 0 0; padding-left:18px; }}
  .caveats {{ margin-top:16px; border-left:3px solid var(--warn); background:#fffaf0; padding:12px 16px; border-radius:8px; font-size:13px; }}
  .caveats ul {{ margin:6px 0 0; padding-left:18px; }}
  .chart-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:18px; }}
  .chart-card {{ border:1px solid var(--line); border-radius:12px; padding:16px; background:#fcfcfd; }}
  .chart-card h3 {{ margin:0; font-size:15px; }}
  .chart-sub {{ margin:2px 0 8px; color:var(--muted); font-size:12px; }}
  .chart-insight {{ margin:8px 0 0; font-size:12px; color:var(--muted); border-top:1px solid var(--line); padding-top:8px; }}
  pre {{ background:#f4f6f8; border:1px solid var(--line); border-radius:10px; padding:14px;
    overflow:auto; font-size:12px; line-height:1.5; white-space:pre-wrap; }}
  pre.inline {{ margin:0; padding:8px; max-height:120px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ text-align:left; padding:9px 10px; border-bottom:1px solid var(--line); vertical-align:top; }}
  th {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.06em; }}
  details summary {{ cursor:pointer; color:var(--accent); font-weight:600; font-size:13px; }}
  footer {{ text-align:center; color:var(--muted); font-size:12px; padding-top:10px; }}
  @media (max-width:640px) {{
    .wrap {{ padding:16px 12px 40px; }}
    header.hero, section {{ padding:20px; }}
    .chart-grid {{ grid-template-columns:1fr; }}
  }}
  @media print {{
    body {{ background:#fff; }}
    section, header.hero, .kpi {{ box-shadow:none; break-inside:avoid; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="eyebrow">Data Analyst AI Agent</div>
    <h1>{_e(insights.get('headline') or 'Analysis report')}</h1>
    <p class="query"><strong>Question:</strong> {_e(state.get('user_query'))}</p>
    <div class="meta">
      <span>Generated <code>{_e(generated)}</code></span>
      <span>Provider <code>{_e(provider)}</code></span>
      <span>Model <code>{_e(model)}</code></span>
      <span>Report <code>{_e(report_id)}</code></span>
      {f'<span>Trace <code>{_e(state.get("trace_id"))}</code></span>' if state.get('trace_id') else ''}
    </div>
  </header>

  <div class="kpis">
    <div class="kpi"><div class="label">Rows</div><div class="value">{int(overview.get('rows', 0)):,}</div></div>
    <div class="kpi"><div class="label">Columns</div><div class="value">{int(overview.get('columns', 0))}</div></div>
    <div class="kpi"><div class="label">Data quality</div><div class="value">{_pct(quality.get('overall', 0))}</div></div>
    <div class="kpi"><div class="label">Missing cells</div><div class="value">{int(overview.get('missing_cells', 0)):,}</div></div>
    <div class="kpi"><div class="label">Execution</div><div class="value">{execution_time:.1f}s</div></div>
  </div>

  <section>
    <h2>Data quality</h2>
    <p class="section-sub">Completeness, uniqueness, consistency and validity, weighted into the overall score.</p>
    <div class="meters">{meters}</div>
  </section>

  <section>
    <h2>Key insights</h2>
    <p class="section-sub">Each insight is grounded against the computed fact sheet; unsupported figures are flagged.</p>
    {insight_cards or '<p>No insights were generated.</p>'}
    {caveat_html}
  </section>

  <section>
    <h2>Visual analysis</h2>
    <p class="section-sub">Charts are generated from the data, not from the model.</p>
    <div class="chart-grid">{chart_html}</div>
  </section>

  <section>
    <h2>Data quality detail</h2>
    <h3>Missing values</h3>
    <pre>{_e(state.get('missing_info'))}</pre>
    <h3>Outliers</h3>
    <pre>{_e(state.get('outlier_info'))}</pre>
  </section>

  <section>
    <h2>Statistical analysis</h2>
    <pre>{_e(state.get('statistical_tests'))}</pre>
    <h3>Trends</h3>
    <pre>{_e(state.get('trend_analysis'))}</pre>
  </section>

  <section>
    <h2>Agent analysis</h2>
    <p class="section-sub">The tool-using agent's evidence-backed answer.</p>
    <pre>{_e(state.get('agent_answer'))}</pre>
    <details>
      <summary>Tool trace ({len(state.get('tool_trace') or [])} calls)</summary>
      <table>
        <thead><tr><th>Tool</th><th>Arguments</th><th>Result preview</th></tr></thead>
        <tbody>{_tool_rows(state.get('tool_trace') or [])}</tbody>
      </table>
    </details>
  </section>

  <footer>
    Generated by {_e(settings.PROJECT_NAME)} v{_e(settings.VERSION)} · {_e(provider)} / {_e(model)}
  </footer>
</div>
</body>
</html>"""

    report_dir = BASE_DIR / settings.REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"{report_id}.html"
    path.write_text(document, encoding="utf-8")

    # Keep the legacy filename working for existing clients.
    legacy = BASE_DIR / "enhanced_analyst_report.html"
    legacy.write_text(document, encoding="utf-8")
    return str(path)
