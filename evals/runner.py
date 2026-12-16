"""Evaluation runner + in-memory job manager used by the API and CLI."""
from __future__ import annotations

import asyncio
import io
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from core.config import BASE_DIR, settings
from evals.judge import judge_case
from evals.metrics import aggregate, score_case
from services.data_analyst import DataAnalystService

logger = logging.getLogger(__name__)

CASES_PATH = BASE_DIR / "evals" / "cases.json"
DEFAULT_DATASET = BASE_DIR / "Data" / "sales_data_sample.csv"

_jobs: dict[str, dict] = {}


def load_cases() -> list[dict]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise RuntimeError(f"Could not read {path}")


def _write_results(run_id: str, payload: dict) -> tuple[Path, Path]:
    out_dir = BASE_DIR / settings.EVAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{run_id}.json"
    md_path = out_dir / f"{run_id}.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    summary = payload.get("summary") or {}
    lines = [
        f"# Evaluation run {run_id}",
        "",
        f"- Date: {payload.get('timestamp')}",
        f"- Cases: {summary.get('cases')}",
        f"- Passed (overall >= 0.70): {summary.get('passed')}",
        f"- Mean overall: {summary.get('overall')}",
        f"- Mean number match: {summary.get('number_match')}",
        f"- Mean keyword recall: {summary.get('keyword_recall')}",
        f"- Mean structure: {summary.get('structure')}",
        f"- Mean groundedness: {summary.get('groundedness')}",
        f"- Mean latency: {summary.get('latency_s')}s",
        "",
        "| Case | Overall | Numbers | Keywords | Structure | Grounded | Latency |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in payload.get("cases") or []:
        lines.append(
            f"| {row['case_id']} | {row['overall']:.2f} | {row['number_match']:.2f} | "
            f"{row['keyword_recall']:.2f} | {row['structure']:.2f} | "
            f"{row['groundedness']:.2f} | {row['latency_s']:.1f}s |"
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


async def run_evaluation(
    *,
    cases: list[dict] | None = None,
    limit: int | None = None,
    judge: bool = False,
    dataset_path: str | None = None,
    progress: Callable[[dict], None] | None = None,
) -> dict:
    cases = cases or load_cases()
    if limit:
        cases = cases[:limit]
    dataset = Path(dataset_path) if dataset_path else DEFAULT_DATASET
    df = _read_csv(dataset)

    service = DataAnalystService()
    rows: list[dict] = []
    for index, case in enumerate(cases, 1):
        if progress:
            progress({"stage": "running", "case": case.get("id"), "index": index, "total": len(cases)})
        try:
            outcome = await asyncio.wait_for(
                service.run_analysis_async(
                    df,
                    case["query"],
                    dataset_path=str(dataset),
                    session_id=f"eval-{case.get('id')}",
                ),
                timeout=300,
            )
        except asyncio.TimeoutError:
            outcome = {
                "success": False,
                "error": "Case timed out after 300s",
                "execution_time": 300.0,
            }
        if not outcome.get("success"):
            rows.append(
                {
                    "case_id": case.get("id"),
                    "query": case.get("query"),
                    "overall": 0.0,
                    "number_match": 0.0,
                    "keyword_recall": 0.0,
                    "structure": 0.0,
                    "groundedness": 0.0,
                    "latency_s": outcome.get("execution_time", 0),
                    "errors": [outcome.get("error", "unknown error")],
                }
            )
            continue

        result = outcome["result"]
        row = score_case(case, result)
        if judge:
            row["judge"] = await judge_case(case, result)
        rows.append(row)

    summary = aggregate(rows)
    if judge:
        judged = [row["judge"] for row in rows if row.get("judge")]
        if judged:
            summary["judge_overall"] = round(
                sum(float(item.get("overall", 0)) for item in judged) / len(judged), 2
            )

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    payload = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset.name,
        "judge_enabled": judge,
        "summary": summary,
        "cases": rows,
    }
    json_path, md_path = _write_results(run_id, payload)
    payload["json_path"] = str(json_path)
    payload["md_path"] = str(md_path)
    if progress:
        progress({"stage": "completed", "summary": summary})
    return payload


def start_job(
    *,
    limit: int | None = None,
    judge: bool = False,
    dataset_path: str | None = None,
) -> str:
    run_id = uuid.uuid4().hex[:10]
    _jobs[run_id] = {
        "run_id": run_id,
        "status": "running",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "progress": {"stage": "starting"},
        "result": None,
        "error": None,
    }

    async def _run() -> None:
        try:
            result = await run_evaluation(
                limit=limit,
                judge=judge,
                dataset_path=dataset_path,
                progress=lambda event: _jobs[run_id].update({"progress": event}),
            )
            _jobs[run_id].update({"status": "completed", "result": result})
        except Exception as exc:
            logger.exception("Evaluation job failed")
            _jobs[run_id].update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})

    asyncio.create_task(_run())
    return run_id


def get_job(run_id: str) -> dict | None:
    return _jobs.get(run_id)


def list_jobs() -> list[dict]:
    return [
        {
            "run_id": job["run_id"],
            "status": job["status"],
            "started_at": job["started_at"],
            "progress": job.get("progress"),
        }
        for job in sorted(_jobs.values(), key=lambda j: j["started_at"], reverse=True)
    ]


def latest_result() -> dict | None:
    out_dir = BASE_DIR / settings.EVAL_DIR
    if not out_dir.exists():
        return None
    files = sorted(out_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None
    try:
        return json.loads(files[0].read_text(encoding="utf-8"))
    except Exception:
        return None
