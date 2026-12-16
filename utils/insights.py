"""Structured insight parsing, validation and grounding.

The LLM is asked for JSON.  We validate the shape with Pydantic and then check
every number in the prose against the fact sheet, so a hallucinated figure is
flagged instead of silently shipped.
"""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from utils.facts import deterministic_insights

NUMBER_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([KMBT])?%?")
MAGNITUDES = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


class Insight(BaseModel):
    title: str = Field(..., min_length=3)
    what: str = ""
    why: str = ""
    impact: str = ""
    action: str = ""
    confidence: str = "medium"
    evidence: list[str] = Field(default_factory=list)
    grounded: bool | None = None
    unsupported_numbers: list[str] = Field(default_factory=list)

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalise_confidence(cls, value: Any) -> str:
        value = str(value or "medium").lower().strip()
        return value if value in {"high", "medium", "low"} else "medium"


class InsightBundle(BaseModel):
    headline: str = ""
    insights: list[Insight] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    grounded: bool | None = None
    unsupported_numbers: list[str] = Field(default_factory=list)


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_json(text: str) -> dict | None:
    text = _strip_fences(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Find the outermost JSON object.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def parse_insights(text: str) -> InsightBundle | None:
    payload = _extract_json(text)
    if not isinstance(payload, dict):
        return None
    if "insights" not in payload and "headline" not in payload:
        return None
    try:
        bundle = InsightBundle.model_validate(payload)
    except ValidationError:
        # Salvage individual insights that do validate.
        salvaged = []
        for item in payload.get("insights", []) if isinstance(payload.get("insights"), list) else []:
            try:
                salvaged.append(Insight.model_validate(item))
            except ValidationError:
                continue
        if not salvaged:
            return None
        bundle = InsightBundle(
            headline=str(payload.get("headline", "")),
            insights=salvaged,
            caveats=[str(c) for c in payload.get("caveats", []) if c],
        )
    return bundle


def _add_number(out: set[float], number: float) -> None:
    if number != number or number in (float("inf"), float("-inf")):
        return
    out.add(round(number, 2))
    out.add(round(number, 0))
    out.add(round(number, 1))
    out.add(round(number, 4))
    # Abbreviated prose ("$3.92M", "58.1%") and ratios ("0.97" -> "97%").
    if abs(number) >= 1_000:
        out.add(round(number / 1e3, 2))
        out.add(round(number / 1e6, 2))
        out.add(round(number / 1e9, 2))
    if abs(number) <= 1:
        out.add(round(number * 100, 2))


def _collect_numbers(value: Any, out: set[float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        try:
            _add_number(out, float(value))
        except (TypeError, ValueError):
            return
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_numbers(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_numbers(item, out)
    elif isinstance(value, str):
        # Tool results arrive as text; their numbers are legitimate evidence.
        for number in _numbers_in_text(value):
            _add_number(out, number)


def _numbers_in_text(text: str) -> list[float]:
    found = []
    for match in NUMBER_RE.finditer(text or ""):
        raw, suffix = match.group(1), (match.group(2) or "").upper()
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        found.append(value * MAGNITUDES.get(suffix, 1.0))
    return found


def _fmt_number(number: float) -> str:
    if abs(number) >= 1_000_000:
        return f"{number:,.0f}"
    if abs(number) >= 1:
        return f"{number:,.2f}".rstrip("0").rstrip(".")
    return f"{number:g}"


def _is_supported(number: float, allowed: set[float], derived: set[float]) -> bool:
    if number in allowed or number in derived:
        return True
    # Small counts and calendar years are common, harmless prose numbers.
    if 0 <= number <= 12 and float(number).is_integer():
        return True
    if 1990 <= number <= 2100 and float(number).is_integer():
        return True
    for candidate in allowed:
        if candidate == 0:
            continue
        if abs(number - candidate) <= max(abs(candidate) * 0.01, 0.01):
            return True
    return False


def _derived_values(allowed: set[float]) -> set[float]:
    """Allow simple derived figures such as percentage-point gaps.

    Analysts routinely subtract two reported shares ("39.1% vs 34.25%, a 4.85
    point gap").  Those differences are legitimate even though the difference
    itself is not a raw fact-sheet value.
    """
    small = sorted({value for value in allowed if abs(value) < 1000})
    derived: set[float] = set()
    for i, a in enumerate(small):
        for b in small[i + 1 :]:
            derived.add(round(abs(a - b), 2))
    return derived


def ground_bundle(bundle: InsightBundle, facts: dict) -> InsightBundle:
    allowed: set[float] = set()
    _collect_numbers(facts, allowed)
    derived = _derived_values(allowed)

    all_unsupported: list[str] = []
    for insight in bundle.insights:
        text = " ".join([insight.title, insight.what, insight.why, insight.impact, insight.action])
        unsupported = []
        for number in _numbers_in_text(text):
            if not _is_supported(number, allowed, derived):
                unsupported.append(_fmt_number(number))
        # De-duplicate while preserving order.
        insight.unsupported_numbers = list(dict.fromkeys(unsupported))
        insight.grounded = not insight.unsupported_numbers
        all_unsupported.extend(insight.unsupported_numbers)

    bundle.unsupported_numbers = list(dict.fromkeys(all_unsupported))
    bundle.grounded = not bundle.unsupported_numbers
    if not bundle.grounded:
        bundle.caveats.append(
            "Some figures could not be matched to the computed fact sheet and are marked for review."
        )
    return bundle


def fallback_bundle(facts: dict, reason: str = "") -> InsightBundle:
    insights = [Insight.model_validate(item) for item in deterministic_insights(facts)]
    bundle = InsightBundle(
        headline="Key findings computed directly from the dataset",
        insights=insights,
        caveats=[reason] if reason else [],
    )
    return ground_bundle(bundle, facts)


def bundle_to_dict(bundle: InsightBundle) -> dict:
    return bundle.model_dump()


def bundle_to_markdown(bundle: InsightBundle) -> str:
    lines = []
    if bundle.headline:
        lines.append(f"### {bundle.headline}")
    for i, insight in enumerate(bundle.insights, 1):
        lines.append(f"\n**{i}. {insight.title}**")
        if insight.what:
            lines.append(f"- **What:** {insight.what}")
        if insight.why:
            lines.append(f"- **Why:** {insight.why}")
        if insight.impact:
            lines.append(f"- **Impact:** {insight.impact}")
        if insight.action:
            lines.append(f"- **Action:** {insight.action}")
        lines.append(f"- **Confidence:** {insight.confidence}")
    if bundle.caveats:
        lines.append("\n**Caveats**")
        for caveat in bundle.caveats:
            lines.append(f"- {caveat}")
    return "\n".join(lines)
