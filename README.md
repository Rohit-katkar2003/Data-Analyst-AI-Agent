---
title: Data Analyst AI Agent
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Data Analyst AI Agent

An AI data analyst that turns a CSV and a plain-English question into **grounded
insights, interactive charts, a downloadable report, and a full evidence trail**.

The agent is built with **LangGraph**, uses **pandas / DuckDB / statistical tools**
plus a local **MCP data server**, is traced with **Langfuse**, and is measured by
an **evaluation harness**. The default model provider is **SenseNova**
(OpenAI-compatible); Google Gemini remains available as a fallback.

---

## What's new in v2

| Area | What changed |
|---|---|
| **LLM** | SenseNova (`sensenova-6.8-flash-lite`) is the default via an OpenAI-compatible endpoint. Gemini is optional. |
| **Agent** | A real tool-calling ReAct loop (bounded) replaces the fixed "generate code" step. |
| **Tools** | Sandboxed pandas execution, read-only DuckDB SQL, group summaries, correlations, time series, statistical tests, and chart creation. |
| **MCP** | A local MCP server (`mcp_servers/data_server.py`) exposes dataset tools over stdio; the agent loads them automatically. |
| **Observability** | Langfuse tracing for the workflow and every LLM call, with quality/latency/tool scores. Graceful no-op when unconfigured. |
| **Evals** | Golden cases, deterministic metrics (number match, keyword recall, structure, grounding), optional LLM judge, CLI + API + UI. |
| **Insights** | Structured JSON insights (`what / why / impact / action / confidence / evidence`) validated with Pydantic and **grounded against a computed fact sheet**. Unsupported numbers are flagged. |
| **Visuals** | Plotly charts built from the data with a validated, colorblind-safe palette, light/dark variants, and a one-line "what to notice" caption per chart. |
| **UI** | A polished single-page app served by FastAPI: drag-and-drop upload, live SSE progress, KPI cards, insight cards, interactive charts, quality meters, agent trace, and an evals panel. |
| **Reliability** | Encoding fallback (UTF-8 / Latin-1), ID-column heuristics, monthly trend aggregation, deterministic insight fallback, and a non-streaming API fallback. |

---

## Architecture

```
CSV upload
   │
   ▼
FastAPI  ──►  LangGraph workflow
   │              │
   │              ├─ data_understanding   profile + fact sheet
   │              ├─ eda_engine           tests + trends
   │              ├─ analysis_agent       LLM ⇄ tools (built-in + MCP)
   │              ├─ generate_insights    structured JSON + grounding
   │              ├─ visualization        Plotly charts
   │              └─ report               HTML report
   │
   ├─ Langfuse tracing (optional)
   ├─ SSE progress stream
   └─ Evals harness (golden cases + metrics + optional judge)
```

### The fact-sheet guardrail

Before the LLM writes anything, the pipeline computes a fact sheet: dataset
shape, quality breakdown, numeric summaries, category shares, group breakdowns,
time-series trend, and correlations. The LLM receives that sheet plus the tool
results. After generation, every number in the prose is checked against the
sheet; insights that cite an unsupported figure are marked **review numbers**
instead of being presented as verified.

---

## Quick start

### 1. Install

```bash
git clone https://github.com/Rohit-katkar2003/Data-Analyst-AI-Agent.git
cd Data-Analyst-AI-Agent

# with uv (recommended)
uv venv .venv --python 3.13
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt

# or with pip
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
LLM_PROVIDER=sensenova
SENSENOVA_API_KEY=your_key
SENSENOVA_MODEL=sensenova-6.8-flash-lite
SENSENOVA_BASE_URL=https://token.sensenova.ai/v1
```

The legacy lowercase names (`sensnova_api_key`, `sensnova_model`,
`sensnova_base_url`) are also accepted.

### 3. Run

One command starts both the FastAPI backend and the Streamlit UI:

```bash
python run.py
```

- UI: <http://localhost:7860>
- API docs: <http://localhost:8000/docs>
- Health: <http://localhost:8000/health>

`run.py` starts FastAPI on `API_PORT` (default 8000) in a background thread and
Streamlit on `PORT` (default 7860). Streamlit talks to the backend over
`BACKEND_URL`, which the launcher sets automatically.

The FastAPI-only entrypoints still work for development:

```bash
python app.py                     # static UI + API on :8000
streamlit run streamlit_app.py    # UI only (expects the API on :8000)
```

### 4. Choose a model (optional)

In the Streamlit sidebar you can override the server model for your session:

1. Enter an **API key** (optional for local endpoints) and a **Base URL**
   (any OpenAI-compatible endpoint, e.g. `https://api.openai.com/v1`).
2. Click **Detect models** — the app calls `{base_url}/models` and lists what
   the endpoint exposes.
3. Pick a model (or type one manually) and click **Test model** to send a
   one-token completion.
4. Run the analysis. The key is used only for that request and is never stored.

Leave the fields blank to use the server's `.env` configuration.

### 5. Try it

Upload `Data/sales_data_sample.csv` and ask:

- *Which product line generates the most revenue?*
- *Which country has the highest sales share?*
- *How did sales trend over time?*
- *How good is the data quality, and what should we fix first?*

---

## Docker

```bash
docker build -t data-analyst-ai-agent .
docker run --rm -p 7860:7860 \
  -e SENSENOVA_API_KEY=your_key \
  -e SENSENOVA_MODEL=sensenova-6.8-flash-lite \
  -e SENSENOVA_BASE_URL=https://token.sensenova.ai/v1 \
  data-analyst-ai-agent
```

Open <http://localhost:7860>. The container exposes a single public port
(7860); FastAPI runs internally on 8000.

## Hugging Face Spaces

1. Create a new Space and choose **Docker** as the SDK (blank template).
2. Push this repository to the Space (or connect the GitHub repo).
3. In **Settings → Variables and secrets**, add `SENSENOVA_API_KEY` (secret)
   and optionally `SENSENOVA_MODEL`, `SENSENOVA_BASE_URL`, `LANGFUSE_*`.
4. The Space builds `Dockerfile` and serves Streamlit on port 7860.

The `README.md` frontmatter already declares `sdk: docker` and `app_port: 7860`.
Users can also enter their own API key / base URL in the sidebar, so the Space
works without server-side LLM credentials.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `sensenova` | `sensenova` or `google` |
| `SENSENOVA_API_KEY` | — | SenseNova key (also `sensnova_api_key`) |
| `SENSENOVA_MODEL` | `sensenova-6.8-flash-lite` | Model id |
| `SENSENOVA_BASE_URL` | `https://token.sensenova.ai/v1` | OpenAI-compatible base URL |
| `GOOGLE_API_KEY` | — | Optional Gemini fallback |
| `LANGFUSE_ENABLED` | `true` | Enable tracing when keys are present |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | — | Langfuse credentials |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse host (or self-hosted) |
| `MCP_ENABLED` | `true` | Load MCP tools |
| `MCP_CONFIG_PATH` | `mcp_config.json` | MCP server config |
| `MAX_UPLOAD_MB` | `25` | Upload limit |
| `MAX_ROWS` | `200000` | Row cap |
| `MAX_AGENT_STEPS` | `6` | Tool-loop budget |
| `PORT` | `7860` | Public Streamlit port (Docker / HF Spaces) |
| `API_PORT` | `8000` | Internal FastAPI port |
| `BACKEND_URL` | `http://127.0.0.1:8000` | Backend URL used by Streamlit |

---

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/analyze` | Upload CSV + query, return the full result |
| `POST` | `/api/v1/analyze/stream` | Same, streamed as SSE stage events |
| `GET` | `/api/v1/analyze/report/{report_id}` | Download the HTML report |
| `GET` | `/api/v1/analyze/report` | Latest report (legacy) |
| `GET` | `/api/v1/datasets/{id}/preview` | Dataset preview + quality |
| `GET` | `/api/v1/tools` | Built-in tool catalogue |
| `GET` | `/api/v1/mcp/tools` | Live MCP tool catalogue |
| `GET` | `/api/v1/observability/status` | Langfuse status |
| `GET` | `/api/v1/config` | Public config (no secrets) |
| `POST` | `/api/v1/llm/models` | List models for an API key + base URL |
| `POST` | `/api/v1/llm/verify` | One-token completion to test a model |
| `GET` | `/api/v1/evals/cases` | Golden cases |
| `POST` | `/api/v1/evals/run` | Start an evaluation job |
| `GET` | `/api/v1/evals/runs/{id}` | Job status / results |
| `GET` | `/api/v1/evals/latest` | Latest evaluation result |

Example:

```bash
curl -X POST "http://localhost:8000/api/v1/analyze" \
  -F "user_query=Which product line generates the most revenue?" \
  -F "file=@Data/sales_data_sample.csv"
```

---

## Tools

Built-in tools (see `tools/builtin.py`):

| Tool | What it does |
|---|---|
| `list_columns` | Column names, dtypes, missing/unique counts |
| `profile_dataset` | Schema, missingness, outliers, quality score |
| `sample_rows` | First *n* rows |
| `run_pandas` | AST-validated pandas code with a restricted builtin set |
| `sql_query` | Read-only DuckDB SQL over the `df` table |
| `group_summary` | Group-by aggregation (sum/mean/median/count/min/max) |
| `correlation_analysis` | Strongest Pearson correlations |
| `time_series_analysis` | Monthly trend, growth, direction |
| `statistical_test` | Shapiro-Wilk, Welch t-test, one-way ANOVA |
| `create_chart` | Bar / line / scatter / histogram / box / heatmap |

MCP tools (see `mcp_servers/data_server.py`): `dataset_profile`,
`dataset_columns`, `dataset_sample`, `dataset_sql`, `dataset_value_counts`,
`dataset_group_summary`, `dataset_time_series`.

> **Security note:** `run_pandas` is a *restricted* executor, not a hardened
> sandbox. It blocks imports, dunder access, file-writing methods, `while`
> loops and dangerous builtins, but it runs in-process. Do not expose this app
> to untrusted users without adding OS-level isolation.

---

## MCP

The app spawns the local server over stdio using `mcp_config.json`:

```json
{
  "servers": {
    "data": {
      "command": "${PYTHON}",
      "args": ["${PROJECT_ROOT}/mcp_servers/data_server.py"],
      "transport": "stdio"
    }
  }
}
```

`${PYTHON}` and `${PROJECT_ROOT}` are substituted at runtime. To add another
MCP server, add an entry to `servers`; its tools are loaded automatically.

Smoke-test the server directly:

```bash
python mcp_servers/data_server.py
```

---

## Observability (Langfuse)

1. Create a project at <https://cloud.langfuse.com> (or self-host).
2. Put the public/secret keys in `.env`.
3. Restart the app.

Each analysis creates a trace with the workflow span, every LLM generation, and
scores for `data_quality`, `insight_groundedness`, `latency_seconds`,
`tool_calls` and `chart_count`. The UI shows a link to the trace when available.
Without keys, tracing is a no-op and the app works normally.

---

## Evaluations

```bash
# quick run (first 3 cases)
python -m evals.run_evals --limit 3

# full suite with the LLM judge
python -m evals.run_evals --judge
```

Metrics:

- **Number match** — expected figures appear in the answer within tolerance.
- **Keyword recall** — required terms (e.g. `Classic Cars`, `USA`) are present.
- **Structure** — insights contain `what / why / impact / action`.
- **Groundedness** — insights pass the fact-sheet number check.
- **Overall** — weighted 40/20/20/20.
- **LLM judge** (optional) — accuracy, grounding, actionability (1–5).

Results are written to `evals/results/<run_id>.json` and `.md`, and are also
available in the UI's **Evals** panel and through the API.

---

## Project structure

```
├── app.py / server.py          # uvicorn launchers
├── app/                        # FastAPI app, schemas, endpoints
├── agents/                     # LangGraph state, nodes, workflow
├── tools/                      # built-in tools, registry, MCP client
├── mcp_servers/data_server.py  # local MCP data server
├── core/                       # config, LLM factory, observability, logging
├── services/data_analyst.py    # orchestration (MCP + tracing + streaming)
├── utils/                      # profiling, facts, charts, insights, report
├── evals/                      # cases, metrics, judge, runner, CLI
├── static/                     # single-page UI (HTML/CSS/JS)
├── streamlit_app.py            # optional Streamlit client
├── Data/                       # sample dataset
└── requirements.txt
```

---

## Optional Streamlit client

```bash
streamlit run streamlit_app.py
```

It talks to the same FastAPI backend at `http://localhost:8000`.

---

## Development

```bash
# unit tests (no LLM calls)
pytest -q

# evaluation suite
python -m evals.run_evals --limit 3
python -m evals.run_evals --judge

# headless UI smoke test (requires playwright + Chrome)
pip install -r requirements-dev.txt
python scripts/ui_test.py
```

The UI smoke test uploads `Data/sales_data_sample.csv`, runs an analysis, and
writes screenshots for the insights, charts, quality, agent-trace and dark-mode
views to `ui_screens/`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No LLM credentials found` | Set `SENSENOVA_API_KEY` in `.env` and restart. |
| Insights say "computed deterministically" | The model returned invalid JSON or hit the token limit. Check the `errors` list; the fallback is intentional. |
| `MCP session failed` | Run `python mcp_servers/data_server.py` to see the server error; check `mcp_config.json`. |
| Langfuse badge is off | Add `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`; tracing is optional. |
| CSV shows mojibake in the preview | The backend handles Latin-1; the browser preview may differ. The analysis uses the correct encoding. |
| Analysis is slow | SenseNova is a reasoning model. Expect 30–90s; the UI streams progress. |

---

## License

MIT.

## Acknowledgements

FastAPI · LangGraph · LangChain · SenseNova · Langfuse · MCP · Plotly · pandas ·
DuckDB · SciPy
