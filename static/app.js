/* Data Analyst AI Agent - front-end controller */
(() => {
  "use strict";

  const API = "/api/v1";
  const STAGES = [
    { key: "data_understanding", label: "Profile dataset" },
    { key: "eda_engine", label: "Exploratory analysis" },
    { key: "analysis_agent", label: "Agent tool calls" },
    { key: "generate_insights", label: "Synthesise insights" },
    { key: "visualization", label: "Build charts" },
    { key: "report", label: "Render report" },
  ];

  const state = {
    file: null,
    preview: null,
    result: null,
    theme: localStorage.getItem("da-theme") || "light",
    timer: null,
    startedAt: 0,
    evalPoll: null,
    chartsRendered: false,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
  const fmtInt = (value) => Number(value ?? 0).toLocaleString();
  const fmtPct = (value, digits = 0) => `${(Number(value ?? 0) * 100).toFixed(digits)}%`;
  const fmtSec = (value) => `${Number(value ?? 0).toFixed(1)}s`;
  const fmtNum = (value) => {
    const n = Number(value ?? 0);
    if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
    if (Math.abs(n) >= 1e3) return n.toLocaleString(undefined, { maximumFractionDigits: 0 });
    return n.toLocaleString(undefined, { maximumFractionDigits: 2 });
  };

  function toast(message, isError = false) {
    const el = $("toast");
    el.textContent = message;
    el.classList.toggle("error", isError);
    el.classList.add("show");
    clearTimeout(el._timer);
    el._timer = setTimeout(() => el.classList.remove("show"), 4200);
  }

  async function fetchJSON(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      try {
        const body = await response.json();
        detail = body.detail || body.error || detail;
      } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    return response.json();
  }

  /* ------------------------------------------------------------- theme */
  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("da-theme", theme);
    if (state.result && state.chartsRendered) renderCharts();
  }

  /* ------------------------------------------------------------ status */
  async function loadStatus() {
    // Provider + tracing are fast; show them before the MCP server boots.
    try {
      const [config, obs] = await Promise.all([
        fetchJSON(`${API}/config`),
        fetchJSON(`${API}/observability/status`),
      ]);

      const providerBadge = $("providerBadge");
      providerBadge.innerHTML = `<span class="dot"></span>${esc(config.provider)} · ${esc(config.model)}`;
      providerBadge.classList.toggle("ok", !!config.llm_configured);
      providerBadge.classList.toggle("bad", !config.llm_configured);

      const langfuseBadge = $("langfuseBadge");
      const langfuseOn = !!obs.connected;
      langfuseBadge.innerHTML = `<span class="dot"></span>Langfuse ${langfuseOn ? "on" : "off"}`;
      langfuseBadge.classList.toggle("ok", langfuseOn);
      langfuseBadge.classList.toggle("warn", !langfuseOn && !!obs.enabled);
      langfuseBadge.classList.toggle("bad", !obs.enabled);

      $("statProvider").textContent = config.provider || "—";
      $("statModel").textContent = config.model || "—";
      $("statTracing").textContent = langfuseOn ? "Langfuse" : "local";
    } catch (error) {
      console.warn("Status load failed", error);
    }

    try {
      const mcp = await fetchJSON(`${API}/mcp/tools`);
      const mcpBadge = $("mcpBadge");
      const mcpCount = (mcp.tools || []).length;
      mcpBadge.innerHTML = `<span class="dot"></span>MCP ${mcp.connected ? mcpCount : "off"}`;
      mcpBadge.classList.toggle("ok", !!mcp.connected);
      mcpBadge.classList.toggle("warn", !mcp.connected);
      $("statMcp").textContent = mcp.connected ? String(mcpCount) : "off";
    } catch (error) {
      $("mcpBadge").innerHTML = `<span class="dot"></span>MCP off`;
      $("mcpBadge").classList.add("warn");
      $("statMcp").textContent = "off";
    }
  }

  /* ------------------------------------------------------------- upload */
  async function readFileText(file) {
    const buffer = await file.arrayBuffer();
    try {
      return new TextDecoder("utf-8", { fatal: true }).decode(buffer);
    } catch (_) {
      return new TextDecoder("latin1").decode(buffer);
    }
  }

  async function handleFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      toast("Please choose a CSV file.", true);
      return;
    }
    state.file = file;
    $("fileMeta").textContent = file.name;
    $("dsName").textContent = file.name;
    $("dsSize").textContent = `${(file.size / 1024).toFixed(1)} KB`;

    try {
      const text = await readFileText(file);
      const parsed = Papa.parse(text, { header: true, skipEmptyLines: true });
      const rows = parsed.data || [];
      const columns = parsed.meta.fields || [];
      state.preview = { rows: rows.length, columns, sample: rows.slice(0, 6) };

      $("dsRows").textContent = fmtInt(rows.length);
      $("dsCols").textContent = fmtInt(columns.length);
      $("dsMissing").textContent = `${(file.size / 1024).toFixed(1)} KB`;

      const shown = columns.slice(0, 8);
      const head = shown.map((c) => `<th>${esc(c)}</th>`).join("");
      const body = state.preview.sample.map((row) => (
        `<tr>${shown.map((c) => `<td>${esc(row[c] ?? "")}</td>`).join("")}</tr>`
      )).join("");
      $("dsPreview").innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
      $("datasetSummary").classList.remove("hidden");
      updateRunButton();
    } catch (error) {
      toast(`Could not parse CSV: ${error.message}`, true);
    }
  }

  function updateRunButton() {
    const query = $("queryInput").value.trim();
    $("runBtn").disabled = !(state.file && query);
  }

  /* ------------------------------------------------------------ progress */
  function buildStepper() {
    $("stepper").innerHTML = STAGES.map((stage) => (
      `<li class="step" data-stage="${stage.key}">
        <span class="dot">${STAGES.indexOf(stage) + 1}</span>
        <span class="step-label">${esc(stage.label)}</span>
        <span class="step-time"></span>
      </li>`
    )).join("");
  }

  function markStage(node, timings) {
    const index = STAGES.findIndex((s) => s.key === node);
    if (index === -1) return;
    STAGES.forEach((stage, i) => {
      const el = document.querySelector(`.step[data-stage="${stage.key}"]`);
      if (!el) return;
      el.classList.toggle("done", i < index);
      el.classList.toggle("running", i === index);
      if (i === index) el.querySelector(".dot").textContent = "•";
      if (i < index) el.querySelector(".dot").textContent = "✓";
    });
    const current = document.querySelector(`.step[data-stage="${node}"] .step-time`);
    if (current && timings && timings[node] !== undefined) {
      current.textContent = fmtSec(timings[node]);
    }
  }

  function completeStepper() {
    STAGES.forEach((stage) => {
      const el = document.querySelector(`.step[data-stage="${stage.key}"]`);
      if (!el) return;
      el.classList.remove("running");
      el.classList.add("done");
      el.querySelector(".dot").textContent = "✓";
    });
  }

  function logLine(message) {
    const log = $("liveLog");
    const line = document.createElement("div");
    line.className = "line";
    line.innerHTML = `<strong>${new Date().toLocaleTimeString()}</strong>  ${esc(message)}`;
    log.appendChild(line);
    log.scrollTop = log.scrollHeight;
  }

  function startTimer() {
    state.startedAt = Date.now();
    clearInterval(state.timer);
    state.timer = setInterval(() => {
      $("progressTimer").textContent = `${((Date.now() - state.startedAt) / 1000).toFixed(1)}s`;
    }, 100);
  }

  function stopTimer() {
    clearInterval(state.timer);
    state.timer = null;
  }

  /* --------------------------------------------------------------- run */
  async function runAnalysis() {
    const query = $("queryInput").value.trim();
    if (!state.file || !query) {
      toast("Choose a CSV and enter a question first.", true);
      return;
    }

    $("emptyState").classList.add("hidden");
    $("results").classList.add("hidden");
    $("progressPanel").classList.remove("hidden");
    $("liveLog").innerHTML = "";
    buildStepper();
    startTimer();
    logLine("Uploading dataset and starting the agent…");
    $("runBtn").disabled = true;

    const form = new FormData();
    form.append("file", state.file);
    form.append("user_query", query);

    try {
      const response = await fetch(`${API}/analyze/stream`, { method: "POST", body: form });
      if (!response.ok || !response.body) {
        throw new Error(`Stream unavailable (${response.status})`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finalResult = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const chunks = buffer.split("\n\n");
        buffer = chunks.pop() || "";
        for (const chunk of chunks) {
          const line = chunk.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          let event;
          try { event = JSON.parse(line.slice(6)); } catch (_) { continue; }

          if (event.type === "stage") {
            if (event.node === "start") {
              logLine("Analysis started.");
            } else {
              markStage(event.node, event.timings);
              logLine(`${event.label || event.node} complete.`);
            }
          } else if (event.type === "result") {
            finalResult = event.data;
          } else if (event.type === "error") {
            throw new Error(event.error || "Analysis failed");
          }
        }
      }

      if (!finalResult) throw new Error("The stream ended without a result.");
      completeStepper();
      logLine("Analysis complete.");
      renderResult(finalResult);
    } catch (error) {
      console.error(error);
      // Fall back to the non-streaming endpoint if the stream itself failed.
      try {
        logLine("Stream failed; retrying with the standard endpoint…");
        const result = await fetchJSON(`${API}/analyze`, { method: "POST", body: form });
        completeStepper();
        renderResult(result);
      } catch (fallbackError) {
        stopTimer();
        $("progressPanel").classList.add("hidden");
        $("emptyState").classList.remove("hidden");
        toast(fallbackError.message || error.message, true);
      }
    } finally {
      stopTimer();
      $("runBtn").disabled = false;
    }
  }

  /* ------------------------------------------------------------ results */
  function renderResult(result) {
    state.result = result;
    state.chartsRendered = false;
    $("progressPanel").classList.add("hidden");
    $("results").classList.remove("hidden");
    $("results").scrollIntoView({ behavior: "smooth", block: "start" });

    const bundle = result.insights || {};
    $("resultHeadline").textContent = bundle.headline || "Analysis complete";
    $("reportLink").href = result.report_id
      ? `${API}/analyze/report/${result.report_id}`
      : `${API}/analyze/report`;

    renderKPIs(result);
    renderInsights(result);
    renderQuality(result);
    renderAgent(result);
    renderCharts();
    switchTab("insights");
  }

  function renderKPIs(result) {
    const quality = result.quality_breakdown || {};
    const kpis = [
      { k: "Rows", v: fmtInt(result.total_rows), s: "records" },
      { k: "Columns", v: fmtInt(result.total_columns), s: "fields" },
      { k: "Data quality", v: fmtPct(result.data_quality_score), s: "weighted score" },
      { k: "Missing cells", v: fmtInt(result.missing_count), s: `${fmtPct(quality.completeness ?? 0)} complete` },
      { k: "Execution", v: fmtSec(result.execution_time), s: `${result.tool_call_count || 0} tool calls` },
      { k: "Charts", v: fmtInt(result.chart_count), s: "generated" },
    ];
    $("kpis").innerHTML = kpis.map((item) => (
      `<div class="kpi"><div class="k">${esc(item.k)}</div><div class="v">${esc(item.v)}</div><div class="s">${esc(item.s)}</div></div>`
    )).join("");
  }

  function renderInsights(result) {
    const bundle = result.insights || {};
    const items = bundle.insights || [];
    const container = $("tab-insights");

    if (!items.length) {
      container.innerHTML = `<p class="muted">No insights were generated. Check the agent trace for details.</p>`;
      return;
    }

    const cards = items.map((item, index) => {
      const confidence = String(item.confidence || "medium").toLowerCase();
      const grounded = item.grounded
        ? `<span class="pill ok">verified</span>`
        : `<span class="pill review">review numbers</span>`;
      const evidence = (item.evidence || []).length
        ? `<div class="evidence"><strong>Evidence</strong><ul>${item.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}</ul></div>`
        : "";
      return `<article class="insight-card">
        <div class="insight-top">
          <span class="insight-num">${String(index + 1).padStart(2, "0")}</span>
          <span class="insight-title">${esc(item.title)}</span>
          <span class="pill ${esc(confidence)}">${esc(confidence)} confidence</span>
          ${grounded}
        </div>
        <div class="insight-grid">
          <div><h4>What</h4><p>${esc(item.what)}</p></div>
          <div><h4>Why</h4><p>${esc(item.why)}</p></div>
          <div><h4>Impact</h4><p>${esc(item.impact)}</p></div>
          <div><h4>Action</h4><p>${esc(item.action)}</p></div>
        </div>
        ${evidence}
      </article>`;
    }).join("");

    const caveats = (bundle.caveats || []).length
      ? `<div class="caveats"><strong>Caveats</strong><ul>${bundle.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>`
      : "";

    container.innerHTML = `<div class="insight-list">${cards}</div>${caveats}`;
  }

  function renderCharts() {
    const container = $("tab-charts");
    const charts = (state.result && state.result.charts) || [];
    if (!charts.length) {
      container.innerHTML = `<p class="muted">No charts were generated for this dataset.</p>`;
      return;
    }
    container.innerHTML = `<div class="chart-grid">${charts.map((chart, index) => (
      `<div class="chart-card">
        <h3>${esc(chart.title)}</h3>
        <p class="chart-sub">${esc(chart.subtitle)}</p>
        <div class="plot" id="plot-${index}"></div>
        <p class="chart-insight">${esc(chart.insight)}</p>
      </div>`
    )).join("")}</div>`;

    charts.forEach((chart, index) => {
      const el = $(`plot-${index}`);
      if (!el || typeof Plotly === "undefined") return;
      const figure = chart.figure[state.theme] || chart.figure.light;
      Plotly.newPlot(el, figure.data, figure.layout, {
        responsive: true,
        displayModeBar: false,
        displaylogo: false,
      });
    });
    state.chartsRendered = true;
  }

  function meter(label, value) {
    const pct = Math.max(0, Math.min(Number(value ?? 0) * 100, 100));
    const tone = pct >= 90 ? "good" : pct >= 70 ? "warn" : "bad";
    return `<div class="meter">
      <div class="m-head"><span>${esc(label)}</span><strong>${pct.toFixed(0)}%</strong></div>
      <div class="track"><div class="fill ${tone}" style="width:${pct.toFixed(1)}%"></div></div>
    </div>`;
  }

  function renderQuality(result) {
    const q = result.quality_breakdown || {};
    const container = $("tab-quality");
    container.innerHTML = `
      <div class="quality-grid">
        ${meter("Completeness", q.completeness)}
        ${meter("Uniqueness", q.uniqueness)}
        ${meter("Consistency", q.consistency)}
        ${meter("Validity", q.validity)}
      </div>
      <div class="detail-block"><h3>Missing values</h3><pre>${esc(result.missing_info || "No missing-value detail.")}</pre></div>
      <div class="detail-block"><h3>Outliers</h3><pre>${esc(result.outlier_info || "No outlier detail.")}</pre></div>
      <div class="detail-block"><h3>Statistical tests</h3><pre>${esc(result.statistical_tests || "No tests were applicable.")}</pre></div>
      <div class="detail-block"><h3>Trend analysis</h3><pre>${esc(result.trend_analysis || "No time-series data detected.")}</pre></div>
    `;
  }

  function renderAgent(result) {
    const trace = result.tool_trace || [];
    const catalogue = result.tool_catalogue || [];
    const mcp = result.mcp || {};
    const errors = result.errors || [];

    const traceRows = trace.length
      ? trace.map((item) => {
          const args = Object.entries(item.args || {}).map(([k, v]) => `${k}=${v}`).join(", ");
          return `<tr>
            <td><code>${esc(item.tool)}</code></td>
            <td>${esc(args)}</td>
            <td><pre>${esc(item.result_preview)}</pre></td>
          </tr>`;
        }).join("")
      : `<tr><td colspan="3" class="muted">No tool calls recorded.</td></tr>`;

    const errorBlock = errors.length
      ? `<div class="caveats"><strong>Warnings</strong><ul>${errors.map((e) => `<li>${esc(e)}</li>`).join("")}</ul></div>`
      : "";

    const traceLink = result.trace_url
      ? `<a href="${esc(result.trace_url)}" target="_blank" rel="noopener">Open Langfuse trace</a>`
      : `<span class="muted">Langfuse trace not available (tracing disabled).</span>`;

    $("tab-agent").innerHTML = `
      <div class="agent-answer">${esc(result.agent_answer || "No agent answer recorded.")}</div>
      <p class="muted" style="font-size:12px;margin-bottom:10px">
        ${traceLink} · MCP ${mcp.connected ? `connected (${(mcp.tools || []).length} tools)` : "not connected"}
      </p>
      <table class="trace-table">
        <thead><tr><th>Tool</th><th>Arguments</th><th>Result preview</th></tr></thead>
        <tbody>${traceRows}</tbody>
      </table>
      <div class="detail-block">
        <h3>Available tools (${catalogue.length})</h3>
        <div class="chips">${catalogue.map((tool) => `<span class="chip" title="${esc(tool.description)}">${esc(tool.name)}</span>`).join("")}</div>
      </div>
      ${errorBlock}
    `;
  }

  /* --------------------------------------------------------------- tabs */
  function switchTab(name) {
    document.querySelectorAll("#resultTabs .tab").forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.tab === name);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${name}`);
    });
    if (name === "charts" && state.result) {
      // Plotly needs a visible container to measure its width.
      requestAnimationFrame(renderCharts);
    }
  }

  /* -------------------------------------------------------------- evals */
  async function loadLatestEvals() {
    try {
      const result = await fetchJSON(`${API}/evals/latest`);
      renderEvals(result);
    } catch (_) { /* no runs yet */ }
  }

  function scoreClass(value) {
    const n = Number(value ?? 0);
    return n >= 0.8 ? "good" : n >= 0.6 ? "warn" : "bad";
  }

  function renderEvals(result) {
    if (!result) return;
    const summary = result.summary || {};
    const cards = [
      ["Overall", summary.overall],
      ["Number match", summary.number_match],
      ["Keyword recall", summary.keyword_recall],
      ["Structure", summary.structure],
      ["Groundedness", summary.groundedness],
      ["Passed", summary.passed !== undefined ? `${summary.passed}/${summary.cases}` : "—"],
    ];
    $("evalSummary").innerHTML = cards.map(([label, value]) => (
      `<div class="kpi"><div class="k">${esc(label)}</div><div class="v">${typeof value === "number" ? value.toFixed(2) : esc(value ?? "—")}</div></div>`
    )).join("");

    const rows = (result.cases || []).map((row) => (
      `<tr>
        <td><strong>${esc(row.case_id)}</strong><div class="muted" style="font-size:11px">${esc(row.query)}</div></td>
        <td class="score ${scoreClass(row.overall)}">${Number(row.overall).toFixed(2)}</td>
        <td class="score ${scoreClass(row.number_match)}">${Number(row.number_match).toFixed(2)}</td>
        <td class="score ${scoreClass(row.keyword_recall)}">${Number(row.keyword_recall).toFixed(2)}</td>
        <td class="score ${scoreClass(row.structure)}">${Number(row.structure).toFixed(2)}</td>
        <td class="score ${scoreClass(row.groundedness)}">${Number(row.groundedness).toFixed(2)}</td>
        <td>${Number(row.latency_s || 0).toFixed(1)}s</td>
      </tr>`
    )).join("");

    $("evalTable").innerHTML = `
      <table class="eval-table">
        <thead><tr><th>Case</th><th>Overall</th><th>Numbers</th><th>Keywords</th><th>Structure</th><th>Grounded</th><th>Latency</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <p class="muted" style="font-size:11px;margin-top:10px">Run ${esc(result.run_id)} · ${esc(result.timestamp)} · dataset ${esc(result.dataset)}</p>
    `;
  }

  async function runEvals() {
    const limit = Number($("evalLimit").value || 3);
    const judge = $("evalJudge").checked;
    $("runEvalsBtn").disabled = true;
    $("evalProgress").textContent = "Starting evaluation…";
    try {
      const started = await fetchJSON(`${API}/evals/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ limit, judge }),
      });
      pollEval(started.run_id);
    } catch (error) {
      $("evalProgress").textContent = "";
      $("runEvalsBtn").disabled = false;
      toast(error.message, true);
    }
  }

  function pollEval(runId) {
    clearInterval(state.evalPoll);
    state.evalPoll = setInterval(async () => {
      try {
        const job = await fetchJSON(`${API}/evals/runs/${runId}`);
        const progress = job.progress || {};
        if (progress.stage === "running") {
          $("evalProgress").textContent = `Running ${progress.case} (${progress.index}/${progress.total})…`;
        } else if (progress.stage === "starting") {
          $("evalProgress").textContent = "Preparing cases…";
        }
        if (job.status === "completed") {
          clearInterval(state.evalPoll);
          $("evalProgress").textContent = "Evaluation complete.";
          $("runEvalsBtn").disabled = false;
          renderEvals(job.result);
        } else if (job.status === "failed") {
          clearInterval(state.evalPoll);
          $("evalProgress").textContent = "";
          $("runEvalsBtn").disabled = false;
          toast(job.error || "Evaluation failed", true);
        }
      } catch (error) {
        clearInterval(state.evalPoll);
        $("runEvalsBtn").disabled = false;
        toast(error.message, true);
      }
    }, 2000);
  }

  /* --------------------------------------------------------------- init */
  function init() {
    applyTheme(state.theme);
    buildStepper();
    loadStatus();
    loadLatestEvals();

    $("themeToggle").addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });

    const dropzone = $("dropzone");
    const fileInput = $("fileInput");
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") fileInput.click();
    });
    dropzone.addEventListener("dragover", (event) => {
      event.preventDefault();
      dropzone.classList.add("drag");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
    dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      dropzone.classList.remove("drag");
      handleFile(event.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", (event) => handleFile(event.target.files[0]));

    $("queryInput").addEventListener("input", updateRunButton);
    $("runBtn").addEventListener("click", runAnalysis);

    document.querySelectorAll(".example").forEach((button) => {
      button.addEventListener("click", () => {
        $("queryInput").value = button.textContent;
        updateRunButton();
        $("queryInput").focus();
      });
    });

    document.querySelectorAll("#resultTabs .tab").forEach((tab) => {
      tab.addEventListener("click", () => switchTab(tab.dataset.tab));
    });

    $("newAnalysisBtn").addEventListener("click", () => {
      state.result = null;
      state.chartsRendered = false;
      $("results").classList.add("hidden");
      $("emptyState").classList.remove("hidden");
      $("queryInput").value = "";
      updateRunButton();
      window.scrollTo({ top: 0, behavior: "smooth" });
    });

    document.querySelectorAll("[data-scroll]").forEach((button) => {
      button.addEventListener("click", () => {
        const target = $(button.dataset.scroll);
        if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });

    $("evalsNavBtn").addEventListener("click", () => {
      $("evals").classList.remove("hidden");
      $("evals").scrollIntoView({ behavior: "smooth", block: "start" });
    });
    $("runEvalsBtn").addEventListener("click", runEvals);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
