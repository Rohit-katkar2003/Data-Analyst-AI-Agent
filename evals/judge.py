"""Optional LLM-as-judge scoring for analyst answers."""
from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from core.llm import get_llm

logger = logging.getLogger(__name__)

SYSTEM = """You are a strict evaluation judge for a data-analysis agent.

Score the answer on three dimensions, each from 1 to 5:
- accuracy: are the numbers and claims correct for the dataset?
- grounding: is every claim supported by the provided evidence?
- actionability: does it give a specific, useful recommendation?

Return ONLY JSON:
{"accuracy": 1-5, "grounding": 1-5, "actionability": 1-5, "overall": 1-5, "rationale": "one sentence"}"""


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


async def judge_case(case: dict, result: dict) -> dict | None:
    answer = (result.get("insights_markdown") or result.get("agent_answer") or "")[:6000]
    prompt = (
        f"Question: {case.get('query')}\n\n"
        f"Rubric: {case.get('rubric', '')}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Evidence (tool trace):\n{json.dumps(result.get('tool_trace') or [], default=str)[:4000]}\n\n"
        "Score the answer now."
    )
    try:
        from core.config import settings

        llm = get_llm(temperature=0.0, max_tokens=2048)
        if settings.resolved_provider == "google":
            judge_llm = llm
        else:
            judge_llm = llm.bind(response_format={"type": "json_object"})
        response = await judge_llm.ainvoke(
            [SystemMessage(content=SYSTEM), HumanMessage(content=prompt)]
        )
        text = response.content if isinstance(response.content, str) else str(response.content)
        payload = _extract_json(text)
        if not payload:
            return None
        for key in ("accuracy", "grounding", "actionability", "overall"):
            if key in payload:
                payload[key] = max(1, min(5, float(payload[key])))
        return payload
    except Exception as exc:
        logger.warning("Judge failed for %s: %s", case.get("id"), exc)
        return None
