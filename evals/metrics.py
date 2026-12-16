"""Deterministic evaluation metrics for analyst answers."""
from __future__ import annotations

import re
from typing import Any

NUMBER_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([KMBT])?%?")
MAGNITUDES = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def extract_numbers(text: str) -> list[float]:
    """Extract numbers, understanding abbreviations such as ``$3.92M``."""
    values = []
    for match in NUMBER_RE.finditer(text or ""):
        raw, suffix = match.group(1), (match.group(2) or "").upper()
        try:
            values.append(float(raw.replace(",", "")) * MAGNITUDES.get(suffix, 1.0))
        except ValueError:
            continue
    return values


def _answer_text(result: dict) -> str:
    parts = [result.get("agent_answer") or "", result.get("insights_markdown") or ""]
    insights = result.get("insights") or {}
    parts.append(insights.get("headline") or "")
    for item in insights.get("insights") or []:
        parts.extend(
            str(item.get(key) or "")
            for key in ("title", "what", "why", "impact", "action")
        )
    return "\n".join(parts)


def number_match(expected: list[dict], text: str) -> tuple[float, list[dict]]:
    if not expected:
        return 1.0, []
    found = extract_numbers(text)
    details = []
    hits = 0
    for item in expected:
        target = float(item["value"])
        tolerance = float(item.get("tolerance", 0.01))
        allowed = max(abs(target) * tolerance, 0.01)
        matched = any(abs(value - target) <= allowed for value in found)
        hits += int(matched)
        details.append({"expected": target, "matched": matched})
    return hits / len(expected), details


def keyword_recall(expected: list[str], text: str) -> tuple[float, list[str]]:
    if not expected:
        return 1.0, []
    lowered = (text or "").lower()
    missing = [word for word in expected if word.lower() not in lowered]
    return (len(expected) - len(missing)) / len(expected), missing


def structure_score(insights: dict) -> float:
    items = insights.get("insights") or []
    if not items:
        return 0.0
    complete = 0
    for item in items:
        if all(str(item.get(key) or "").strip() for key in ("title", "what", "why", "impact", "action")):
            complete += 1
    return complete / len(items)


def groundedness_score(insights: dict) -> float:
    items = insights.get("insights") or []
    if not items:
        return 0.0
    grounded = sum(1 for item in items if item.get("grounded"))
    return grounded / len(items)


def score_case(case: dict, result: dict) -> dict:
    text = _answer_text(result)
    insights = result.get("insights") or {}

    num_score, num_details = number_match(case.get("expected_numbers") or [], text)
    kw_score, missing_keywords = keyword_recall(case.get("expected_keywords") or [], text)
    struct = structure_score(insights)
    grounded = groundedness_score(insights)

    overall = (
        num_score * 0.40
        + kw_score * 0.20
        + struct * 0.20
        + grounded * 0.20
    )

    return {
        "case_id": case.get("id"),
        "query": case.get("query"),
        "number_match": round(num_score, 4),
        "keyword_recall": round(kw_score, 4),
        "structure": round(struct, 4),
        "groundedness": round(grounded, 4),
        "overall": round(overall, 4),
        "missing_keywords": missing_keywords,
        "number_details": num_details,
        "chart_count": result.get("chart_count", 0),
        "tool_call_count": result.get("tool_call_count", 0),
        "latency_s": result.get("execution_time", 0),
        "headline": insights.get("headline", ""),
        "unsupported_numbers": insights.get("unsupported_numbers", []),
        "errors": result.get("errors", []),
    }


def aggregate(case_scores: list[dict]) -> dict:
    if not case_scores:
        return {}
    keys = ("number_match", "keyword_recall", "structure", "groundedness", "overall", "latency_s")
    summary = {}
    for key in keys:
        values = [float(row.get(key, 0)) for row in case_scores]
        summary[key] = round(sum(values) / len(values), 4)
    summary["cases"] = len(case_scores)
    summary["passed"] = sum(1 for row in case_scores if row["overall"] >= 0.7)
    return summary
