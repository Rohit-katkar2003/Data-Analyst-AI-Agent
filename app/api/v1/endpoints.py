from __future__ import annotations

import io
import json
import logging
import re
import uuid
from pathlib import Path

import httpx
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.schemas import (
    AnalysisResponse,
    DatasetPreview,
    EvalRunRequest,
    EvalRunResponse,
    LLMConfigRequest,
    LLMModelsResponse,
    LLMVerifyResponse,
)
from core.config import BASE_DIR, settings
from core.observability import langfuse_status
from evals.runner import get_job, latest_result, list_jobs, load_cases, start_job
from services.data_analyst import DataAnalystService
from tools.builtin import DataContext
from tools.mcp_client import list_mcp_tools
from tools.registry import build_toolset, tool_catalogue
from utils.data_profiling import compute_quality_breakdown, coerce_datetimes

logger = logging.getLogger(__name__)
router = APIRouter()
analyst_service = DataAnalystService()

REPORT_ID_RE = re.compile(r"^[a-f0-9]{6,32}$")
DATASET_ID_RE = re.compile(r"^[a-f0-9]{6,32}$")


def _normalise_base_url(base_url: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        return ""
    if not re.match(r"^https?://", base, re.IGNORECASE):
        base = f"https://{base}"
    return base


def _llm_override(
    api_key: str | None,
    base_url: str | None,
    model: str | None,
) -> dict | None:
    """Return a per-request LLM override, or ``None`` to use server config."""
    api_key = (api_key or "").strip()
    base_url = _normalise_base_url(base_url or "")
    model = (model or "").strip()
    if not (base_url and model):
        return None
    return {
        "api_key": api_key or "not-needed",
        "base_url": base_url,
        "model": model,
        "provider": "openai-compatible",
    }


def read_csv_with_encoding(file_content: bytes) -> pd.DataFrame:
    """Read a CSV trying common encodings (the sample data is Latin-1)."""
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252", "iso-8859-1"):
        try:
            return pd.read_csv(io.BytesIO(file_content), encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            last_error = exc
            continue
    try:
        return pd.read_csv(io.BytesIO(file_content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to read CSV file: {exc}") from exc


async def _load_upload(file: UploadFile) -> tuple[pd.DataFrame, str]:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.MAX_UPLOAD_MB} MB limit.",
        )
    df = read_csv_with_encoding(contents)
    if df.empty:
        raise HTTPException(status_code=400, detail="The CSV contains no rows.")
    if len(df) > settings.MAX_ROWS:
        df = df.head(settings.MAX_ROWS).copy()

    dataset_id = uuid.uuid4().hex[:12]
    path = BASE_DIR / settings.UPLOAD_DIR / f"{dataset_id}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df, str(path)


@router.post("/analyze", response_model=AnalysisResponse)
@router.post("/analyze/", response_model=AnalysisResponse, include_in_schema=False)
async def analyze_data(
    user_query: str = Form(...),
    file: UploadFile = File(...),
    include_visualizations: bool = Form(True),
    llm_api_key: str | None = Form(None),
    llm_base_url: str | None = Form(None),
    llm_model: str | None = Form(None),
):
    """Analyze an uploaded CSV and return insights, charts and a report id."""
    if not user_query.strip():
        raise HTTPException(status_code=400, detail="user_query must not be empty.")
    df, path = await _load_upload(file)
    dataset_id = Path(path).stem

    outcome = await analyst_service.run_analysis_async(
        df,
        user_query.strip(),
        dataset_path=path,
        session_id=dataset_id,
        llm_config=_llm_override(llm_api_key, llm_base_url, llm_model),
    )
    if not outcome.get("success"):
        raise HTTPException(status_code=500, detail=outcome.get("error", "Analysis failed"))
    return AnalysisResponse(**outcome["result"])


@router.post("/analyze/stream")
async def analyze_data_stream(
    user_query: str = Form(...),
    file: UploadFile = File(...),
    include_visualizations: bool = Form(True),
    llm_api_key: str | None = Form(None),
    llm_base_url: str | None = Form(None),
    llm_model: str | None = Form(None),
):
    """Same as /analyze but streams stage events over SSE."""
    if not user_query.strip():
        raise HTTPException(status_code=400, detail="user_query must not be empty.")
    df, path = await _load_upload(file)
    dataset_id = Path(path).stem
    llm_config = _llm_override(llm_api_key, llm_base_url, llm_model)

    async def event_generator():
        async for event in analyst_service.run_analysis_stream(
            df,
            user_query.strip(),
            dataset_path=path,
            session_id=dataset_id,
            llm_config=llm_config,
        ):
            yield f"data: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/analyze/report/{report_id}", response_class=FileResponse)
async def get_report(report_id: str):
    if not REPORT_ID_RE.match(report_id):
        raise HTTPException(status_code=400, detail="Invalid report id.")
    path = BASE_DIR / settings.REPORT_DIR / f"{report_id}.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(path, media_type="text/html", filename=f"data-analyst-{report_id}.html")


@router.get("/analyze/report", response_class=FileResponse)
async def get_latest_report():
    path = BASE_DIR / "enhanced_analyst_report.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No report has been generated yet.")
    return FileResponse(path, media_type="text/html", filename="enhanced_analyst_report.html")


@router.get("/datasets/{dataset_id}/preview", response_model=DatasetPreview)
async def dataset_preview(dataset_id: str, rows: int = 20):
    if not DATASET_ID_RE.match(dataset_id):
        raise HTTPException(status_code=400, detail="Invalid dataset id.")
    path = BASE_DIR / settings.UPLOAD_DIR / f"{dataset_id}.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")
    df = coerce_datetimes(read_csv_with_encoding(path.read_bytes()))
    rows = max(1, min(rows, settings.MAX_PREVIEW_ROWS))
    preview = df.head(rows).where(pd.notnull(df.head(rows)), None).to_dict(orient="records")
    return DatasetPreview(
        dataset_id=dataset_id,
        rows=int(len(df)),
        columns=int(len(df.columns)),
        column_names=[str(c) for c in df.columns],
        dtypes={str(c): str(df[c].dtype) for c in df.columns},
        preview=preview,
        missing_cells=int(df.isnull().sum().sum()),
        quality=compute_quality_breakdown(df),
    )


@router.get("/mcp/tools")
async def mcp_tools():
    return await list_mcp_tools()


@router.get("/tools")
async def builtin_tools():
    ctx = DataContext(df=pd.DataFrame({"sample": [1, 2, 3]}))
    return {"tools": tool_catalogue(build_toolset(ctx))}


@router.get("/observability/status")
async def observability_status():
    return langfuse_status()


@router.get("/config")
async def public_config():
    return settings.public_dict()


@router.post("/llm/models", response_model=LLMModelsResponse)
async def llm_models(request: LLMConfigRequest):
    """List the models exposed by an OpenAI-compatible endpoint."""
    base = _normalise_base_url(request.base_url)
    if not base:
        raise HTTPException(status_code=400, detail="base_url is required.")

    headers = {}
    if request.api_key.strip():
        headers["Authorization"] = f"Bearer {request.api_key.strip()}"

    candidates = [f"{base}/models"]
    if not base.endswith("/v1"):
        candidates.append(f"{base}/v1/models")

    errors: list[str] = []
    async with httpx.AsyncClient(timeout=20) as client:
        for url in candidates:
            try:
                response = await client.get(url, headers=headers)
            except Exception as exc:
                errors.append(f"{url}: {type(exc).__name__}: {exc}")
                continue
            if response.status_code != 200:
                errors.append(f"{url}: HTTP {response.status_code}")
                continue
            try:
                payload = response.json()
            except Exception:
                errors.append(f"{url}: invalid JSON")
                continue

            items = payload.get("data") if isinstance(payload, dict) else payload
            models: list[str] = []
            for item in items or []:
                model_id = item.get("id") if isinstance(item, dict) else item
                if model_id:
                    models.append(str(model_id))
            if models:
                return LLMModelsResponse(models=sorted(set(models)), source=url)
            errors.append(f"{url}: no models listed")

    return LLMModelsResponse(models=[], error="; ".join(errors) or "No models found.")


@router.post("/llm/verify", response_model=LLMVerifyResponse)
async def llm_verify(request: LLMConfigRequest):
    """Send a one-token completion to confirm the key/model work."""
    base = _normalise_base_url(request.base_url)
    model = (request.model or "").strip()
    if not (base and model):
        raise HTTPException(status_code=400, detail="base_url and model are required.")

    headers = {"Content-Type": "application/json"}
    if request.api_key.strip():
        headers["Authorization"] = f"Bearer {request.api_key.strip()}"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word OK."}],
        "max_tokens": 8,
        "temperature": 0,
    }

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(f"{base}/chat/completions", headers=headers, json=body)
    except Exception as exc:
        return LLMVerifyResponse(ok=False, model=model, error=f"{type(exc).__name__}: {exc}")

    if response.status_code != 200:
        return LLMVerifyResponse(
            ok=False,
            model=model,
            error=f"HTTP {response.status_code}: {response.text[:300]}",
        )

    try:
        payload = response.json()
        reply = (payload.get("choices") or [{}])[0].get("message", {}).get("content", "")
    except Exception:
        reply = ""
    return LLMVerifyResponse(ok=True, model=model, reply=str(reply)[:200])


@router.get("/evals/cases")
async def eval_cases():
    return {"cases": load_cases()}


@router.post("/evals/run", response_model=EvalRunResponse)
async def run_evals(request: EvalRunRequest):
    run_id = start_job(limit=request.limit, judge=request.judge, dataset_path=request.dataset_path)
    return EvalRunResponse(run_id=run_id, status="running")


@router.get("/evals/runs")
async def eval_runs():
    return {"runs": list_jobs()}


@router.get("/evals/runs/{run_id}")
async def eval_run(run_id: str):
    job = get_job(run_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return job


@router.get("/evals/latest")
async def eval_latest():
    result = latest_result()
    if result is None:
        raise HTTPException(status_code=404, detail="No evaluation results yet.")
    return result
