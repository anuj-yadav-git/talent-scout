"""LangGraph StateGraph wiring, conditional routers, Send fan-out, and MemorySaver checkpointer."""

from __future__ import annotations

from functools import partial
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout.config import get_settings
from scout.nodes.analyse import (
    analyse_batch_node,
    analyse_fanout_node,
    fanout_batches,
    merge_stats_node,
)
from scout.nodes.brief import write_brief_node
from scout.nodes.broaden import broaden_search_node
from scout.nodes.clarify import clarify_node
from scout.nodes.dedupe import dedupe_filter_node
from scout.nodes.fetch import fetch_postings_node
from scout.nodes.intake import intake_node
from scout.nodes.plan import plan_search_node
from scout.render import render_node
from scout.state import AgentState

_ALLOWED_MSGPACK_MODULES = [
    ("scout.schemas", "HiringRequest"),
    ("scout.schemas", "ClarityCheck"),
    ("scout.schemas", "IntakeResult"),
    ("scout.schemas", "SearchPlan"),
    ("scout.schemas", "Posting"),
    ("scout.schemas", "PostingSkills"),
    ("scout.schemas", "BatchAnalysis"),
    ("scout.schemas", "SkillStat"),
    ("scout.schemas", "EmployerStat"),
    ("scout.schemas", "MarketStats"),
    ("scout.schemas", "Insight"),
    ("scout.schemas", "Recommendations"),
    ("scout.schemas", "RunNotes"),
    ("scout.schemas", "MarketBrief"),
]


def create_checkpointer() -> MemorySaver:
    """Create an in-memory checkpointer configured for scout Pydantic models."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
    return MemorySaver(serde=serde)


def route_clarity(state: AgentState) -> Literal["clarify", "plan_search"]:
    """Route to HITL clarification when needed and under max 2 rounds."""
    if state.get("needs_clarification") and state.get("clarify_rounds", 0) < 2:
        return "clarify"
    return "plan_search"


def route_enough(state: AgentState) -> Literal["analyse_fanout", "broaden_search"]:
    """Proceed to analysis when MIN_POSTINGS is met or max 2 broaden attempts exhausted."""
    min_postings = get_settings().min_postings
    enough = len(state.get("postings", [])) >= min_postings
    if enough or state.get("fetch_attempts", 0) >= 2:
        return "analyse_fanout"
    return "broaden_search"


def build_graph(
    checkpointer: MemorySaver | None = None,
    llm: BaseChatModel | None = None,
):
    """Build and compile the full Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", partial(intake_node, llm=llm))
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", partial(plan_search_node, llm=llm))
    builder.add_node("fetch_postings", partial(fetch_postings_node, llm=llm))
    builder.add_node("dedupe_filter", dedupe_filter_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse_fanout", analyse_fanout_node)
    builder.add_node("analyse_batch", partial(analyse_batch_node, llm=llm))
    builder.add_node("merge_stats", merge_stats_node)
    builder.add_node("write_brief", partial(write_brief_node, llm=llm))
    builder.add_node("render", render_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_clarity,
        {
            "clarify": "clarify",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify", "intake")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_edge("fetch_postings", "dedupe_filter")
    builder.add_conditional_edges(
        "dedupe_filter",
        route_enough,
        {
            "analyse_fanout": "analyse_fanout",
            "broaden_search": "broaden_search",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_conditional_edges("analyse_fanout", fanout_batches, ["analyse_batch"])
    builder.add_edge("analyse_batch", "merge_stats")
    builder.add_edge("merge_stats", "write_brief")
    builder.add_edge("write_brief", "render")
    builder.add_edge("render", END)

    return builder.compile(checkpointer=checkpointer or create_checkpointer())
