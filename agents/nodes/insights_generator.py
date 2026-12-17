from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agents.state import AnalystState
from core.config import settings
from core.llm import LLMConfig, get_llm
from core.observability import get_callback_handler
from utils.facts import compact_fact_sheet
from utils.insights import (
    bundle_to_dict,
    bundle_to_markdown,
    fallback_bundle,
    ground_bundle,
    parse_insights,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior business analyst presenting to executives.

Return ONLY a JSON object with this exact shape:
{
  "headline": "one sentence that answers the business question",
  "insights": [
    {
      "title": "short, specific headline",
      "what": "the finding, with exact numbers from the evidence",
      "why": "the most likely driver, grounded in the evidence",
      "impact": "the business consequence",
      "action": "a specific, actionable recommendation",
      "confidence": "high | medium | low",
      "evidence": ["column=value", "metric=number"]
    }
  ],
  "caveats": ["limitations a decision-maker should know"]
}

Rules:
- 3 to 5 insights. Quality over quantity.
- Every number MUST appear in the fact sheet or tool results. Never estimate.
- Use real column names and category values.
- If the evidence does not support a claim, omit the claim.
- Keep each field to 1-2 sentences.
- Be concise. Do not reason beyond the supplied evidence.
- Do not wrap the JSON in markdown fences."""


def _evidence_text(state: AnalystState) -> str:
    parts = []
    for item in (state.get("tool_trace") or [])[-8:]:
        parts.append(f"[{item.get('tool')}] {item.get('result_preview', '')}")
    return "\n\n".join(parts)[:3000]


def _build_prompt(state: AnalystState, *, compact: bool = True) -> str:
    facts = state.get("facts") or {}
    if compact:
        evidence = compact_fact_sheet(facts, max_chars=5000)
        tool_text = _evidence_text(state)[:2500]
        answer = (state.get("agent_answer") or "")[:2500]
    else:
        # Minimal retry: the agent answer already contains the key numbers.
        evidence = compact_fact_sheet(facts, max_chars=2500)
        tool_text = ""
        answer = (state.get("agent_answer") or "")[:1800]
    return (
        f"Business question: {state.get('user_query', '')}\n\n"
        f"Evidence:\n{evidence}\n\n"
        f"Tool results:\n{tool_text}\n\n"
        f"Agent analysis:\n{answer}\n\n"
        "Return the JSON now."
    )


async def _invoke_json(llm, prompt: str, call_config: dict, *, json_mode: bool) -> str:
    if json_mode:
        json_llm = llm.bind(response_format={"type": "json_object"})
    else:
        # Gemini uses its own structured-output path; a plain prompt is the
        # safest fallback and the parser tolerates surrounding prose.
        json_llm = llm
    response = await json_llm.ainvoke(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)],
        config=call_config,
    )
    return response.content if isinstance(response.content, str) else str(response.content)


async def generate_insights_node(state: AnalystState) -> dict:
    started = time.perf_counter()
    facts = state.get("facts") or {}
    errors = list(state.get("errors") or [])

    bundle = None
    handler = get_callback_handler()
    call_config: dict[str, Any] = {}
    if handler is not None:
        call_config["callbacks"] = [handler]

    override = LLMConfig.from_dict(state.get("llm_config"))
    # Gemini needs a plain prompt; OpenAI-compatible endpoints support JSON mode.
    json_mode = override is not None or settings.resolved_provider != "google"

    try:
        llm = get_llm(temperature=0.2, max_tokens=8192, override=override)
        # First attempt: focused evidence pack.
        text = await _invoke_json(
            llm, _build_prompt(state, compact=True), call_config, json_mode=json_mode
        )
        bundle = parse_insights(text)

        # Second attempt: minimal prompt, in case the model over-reasoned.
        if bundle is None:
            logger.warning("Insight JSON parse failed; retrying with a minimal prompt")
            text = await _invoke_json(
                llm, _build_prompt(state, compact=False), call_config, json_mode=json_mode
            )
            bundle = parse_insights(text)
    except Exception as exc:
        logger.warning("Insight generation failed: %s", exc)
        errors.append(f"Insight generation failed: {type(exc).__name__}: {exc}")
        # One retry with the minimal prompt after a length/parse failure.
        try:
            llm = get_llm(temperature=0.2, max_tokens=8192, override=override)
            text = await _invoke_json(
                llm, _build_prompt(state, compact=False), call_config, json_mode=json_mode
            )
            bundle = parse_insights(text)
        except Exception as retry_exc:
            logger.warning("Insight retry failed: %s", retry_exc)
            errors.append(f"Insight retry failed: {type(retry_exc).__name__}: {retry_exc}")

    if bundle is None or not bundle.insights:
        bundle = fallback_bundle(
            facts,
            reason="Insights were computed deterministically because the language model did not return valid JSON.",
        )

    # Ground against the fact sheet plus the tool evidence.
    grounding_corpus = dict(facts)
    grounding_corpus["tool_evidence"] = _evidence_text(state)
    grounding_corpus["agent_answer"] = state.get("agent_answer", "")
    bundle = ground_bundle(bundle, grounding_corpus)

    timings = dict(state.get("timings") or {})
    timings["generate_insights"] = round(time.perf_counter() - started, 3)

    return {
        "insights": bundle_to_dict(bundle),
        "insights_markdown": bundle_to_markdown(bundle),
        "errors": errors,
        "timings": timings,
    }
