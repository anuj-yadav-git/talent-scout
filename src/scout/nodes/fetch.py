"""Job fetching node using LLM bind_tools([search_jobs]) with bounded tool loop."""

from __future__ import annotations

import json
import uuid
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from scout.config import get_settings
from scout.llm import LLMUsageTracker, get_fallback_llm, get_llm
from scout.schemas import Posting, SearchPlan
from scout.state import AgentState
from scout.tools import search_jobs

MAX_TOOL_CALLS = 6

_FETCH_SYSTEM_PROMPT = """You are a job-market data collector.
Use the `search_jobs` tool to fetch job postings for the given SearchPlan.
Call `search_jobs` for the primary title variants (and page 1/2 if needed), respecting `country`, `where`, and `max_days_old`.
Stop calling tools once you have gathered enough results or after at most 6 tool calls.
"""


class _OfflinePlanToolModel:
    """Deterministic tool-calling adapter used when LLM_PROVIDER=fake.

    Implements `.bind_tools()` so offline runs exercise the exact same tool-calling
    and `ToolMessage` loop as live LLM runs.
    """

    def __init__(self, plan: SearchPlan) -> None:
        self._plan = plan
        self._called = False

    def bind_tools(self, tools: Sequence[Any]) -> "_OfflinePlanToolModel":
        return self

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        if self._called:
            return AIMessage(content="Finished fetching planned job postings.")
        self._called = True
        tool_calls = []
        for idx, variant in enumerate(self._plan.title_variants[:2], start=1):
            tool_calls.append(
                {
                    "id": f"call_{idx}_{uuid.uuid4().hex[:8]}",
                    "name": "search_jobs",
                    "args": {
                        "what": variant,
                        "where": self._plan.location,
                        "country": self._plan.country_code,
                        "max_days_old": self._plan.max_days_old,
                        "page": 1,
                        "results_per_page": 50,
                    },
                    "type": "tool_call",
                }
            )
        return AIMessage(content="", tool_calls=tool_calls)


def fetch_postings_node(
    state: AgentState,
    llm: BaseChatModel | None = None,
    tracker: LLMUsageTracker | None = None,
) -> dict[str, Any]:
    """Fetch postings by binding `search_jobs` to the chat model in a bounded loop."""
    cfg = get_settings()
    plan = state["plan"]
    existing_postings = list(state.get("postings", []))

    active_llm = llm if llm is not None else get_llm()
    model_with_tools = (
        _OfflinePlanToolModel(plan)
        if active_llm is None
        else active_llm.bind_tools([search_jobs])
    )
    fallback_model_used = False

    messages: list[BaseMessage] = [
        SystemMessage(content=_FETCH_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"SearchPlan: title_variants={plan.title_variants}, "
                f"where='{plan.location}', country='{plan.country_code}', "
                f"max_days_old={plan.max_days_old}, target_postings={plan.target_postings}."
            )
        ),
    ]

    collected: list[Posting] = list(existing_postings)
    notes: list[str] = []
    tool_calls_used = 0

    for _ in range(MAX_TOOL_CALLS):
        if len(collected) >= cfg.max_postings:
            notes.append(f"Reached MAX_POSTINGS cap ({cfg.max_postings}) during fetch.")
            break

        if tracker is not None:
            tracker.check_budget()
        try:
            ai_msg = model_with_tools.invoke(messages)
        except Exception as exc:
            if not fallback_model_used:
                fallback_model_used = True
                fallback_llm = get_fallback_llm()
                if fallback_llm is not None:
                    try:
                        model_with_tools = fallback_llm.bind_tools([search_jobs])
                        ai_msg = model_with_tools.invoke(messages)
                        notes.append(
                            f"Primary fetch-model failed ({exc}); switched to fallback model."
                        )
                    except Exception as fallback_exc:
                        model_with_tools = _OfflinePlanToolModel(plan)
                        ai_msg = model_with_tools.invoke(messages)
                        notes.append(
                            f"Primary and fallback fetch-models failed "
                            f"({exc}; {fallback_exc}); used deterministic tool planning."
                        )
                else:
                    model_with_tools = _OfflinePlanToolModel(plan)
                    ai_msg = model_with_tools.invoke(messages)
                    notes.append(
                        f"Fetch-model failed ({exc}); used deterministic tool planning."
                    )
            else:
                model_with_tools = _OfflinePlanToolModel(plan)
                ai_msg = model_with_tools.invoke(messages)
                notes.append(
                    f"Fetch-model failed ({exc}); used deterministic tool planning."
                )
        if tracker is not None:
            tracker.record_call(ai_msg)
        messages.append(ai_msg)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            break

        for tc in tool_calls:
            if tool_calls_used >= MAX_TOOL_CALLS:
                break
            tool_calls_used += 1
            args = tc.get("args", {})
            result = search_jobs.invoke(args)

            if not result.get("ok", True):
                err_msg = result.get("error", "Unknown search_jobs error")
                notes.append(f"search_jobs error for '{args.get('what', '')}': {err_msg}")
            else:
                batch_items = result.get("results", [])
                for raw_item in batch_items:
                    if len(collected) >= cfg.max_postings:
                        break
                    collected.append(Posting.model_validate(raw_item))

            messages.append(
                ToolMessage(
                    content=json.dumps(
                        {
                            "ok": result.get("ok", True),
                            "count": result.get("count", 0),
                            "returned": len(result.get("results", [])),
                            "source": result.get("source"),
                            "error": result.get("error"),
                        }
                    ),
                    tool_call_id=tc["id"],
                )
            )

    notes.append(
        f"Fetched {len(collected) - len(existing_postings)} raw posting(s) across {tool_calls_used} tool call(s)."
    )

    return {
        "postings": collected,
        "raw_posting_count": len(collected),
        "run_notes": notes,
    }
