"""Parallel batch skill extraction (Send fan-out) and deterministic stat merging."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from scout.config import get_settings
from scout.llm import LLMUsageTracker, get_llm, invoke_structured
from scout.schemas import BatchAnalysis, Posting, PostingSkills
from scout.skills import canonicalize_skills, extract_skills_deterministic
from scout.state import AgentState
from scout.stats import compute_market_stats

BATCH_SIZE = 25

_ANALYSE_SYSTEM_PROMPT = """You extract technical and domain skills from job postings.
For each posting in the batch, return a PostingSkills item with:
- `posting_id`: exact matching ID from the input
- `skills`: concise list of canonical skill names mentioned (e.g. SQL, Python, Power BI, AWS)
- `seniority_hint`: optional seniority level inferred from title/description (Junior, Mid, Senior, Lead, or null)
Do not invent skills not supported by the posting text.
"""


def analyse_fanout_node(state: AgentState) -> dict[str, Any]:
    """Prepare postings for parallel batch analysis, capping at MAX_POSTINGS."""
    cfg = get_settings()
    postings = list(state.get("postings", []))
    notes: list[str] = []

    if len(postings) < cfg.min_postings:
        notes.append(
            f"Limited data: proceeding with {len(postings)} posting(s) (< MIN_POSTINGS={cfg.min_postings})."
        )

    if len(postings) > cfg.max_postings:
        notes.append(
            f"Sampled postings from {len(postings)} down to MAX_POSTINGS={cfg.max_postings}."
        )
        postings = postings[: cfg.max_postings]

    return {
        "postings": postings,
        "run_notes": notes,
    }


def fanout_batches(state: AgentState) -> list[Send]:
    """Split postings into ~25-posting batches and fan out via LangGraph Send."""
    postings = state.get("postings", [])
    if not postings:
        return [
            Send(
                "analyse_batch",
                {
                    "batch_index": 0,
                    "postings": [],
                    "request": state.get("request"),
                },
            )
        ]

    sends: list[Send] = []
    for idx in range(0, len(postings), BATCH_SIZE):
        batch = postings[idx : idx + BATCH_SIZE]
        sends.append(
            Send(
                "analyse_batch",
                {
                    "batch_index": idx // BATCH_SIZE,
                    "postings": batch,
                    "request": state.get("request"),
                },
            )
        )
    return sends


def analyse_batch_node(
    state: dict[str, Any],
    llm: BaseChatModel | None = None,
    tracker: LLMUsageTracker | None = None,
) -> dict[str, Any]:
    """Extract skills for a batch of postings (LLM structured output or deterministic fallback)."""
    raw_batch = state.get("postings", [])
    postings = [
        p if isinstance(p, Posting) else Posting.model_validate(p)
        for p in raw_batch
    ]
    batch_index = state.get("batch_index", 0)

    if not postings:
        return {"batch_results": [BatchAnalysis(items=[])]}

    active_llm = llm if llm is not None else get_llm()
    if active_llm is None:
        items = [
            PostingSkills(
                posting_id=p.id,
                skills=extract_skills_deterministic(f"{p.title} {p.description}"),
            )
            for p in postings
        ]
        return {"batch_results": [BatchAnalysis(items=items)]}

    compact_payload = [
        {
            "posting_id": p.id,
            "title": p.title,
            "description": p.description[:600],
        }
        for p in postings
    ]
    messages = [
        SystemMessage(content=_ANALYSE_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(compact_payload)),
    ]

    try:
        batch_out = invoke_structured(BatchAnalysis, messages, llm=active_llm, tracker=tracker)
        cleaned_items = [
            PostingSkills(
                posting_id=item.posting_id,
                skills=canonicalize_skills(item.skills),
                seniority_hint=item.seniority_hint,
            )
            for item in batch_out.items
        ]
        return {"batch_results": [BatchAnalysis(items=cleaned_items)]}
    except Exception as exc:
        # Graceful degradation per PRD Section 9
        fallback_items = [
            PostingSkills(
                posting_id=p.id,
                skills=extract_skills_deterministic(f"{p.title} {p.description}"),
            )
            for p in postings
        ]
        return {
            "batch_results": [BatchAnalysis(items=fallback_items)],
            "run_notes": [
                f"Batch {batch_index} LLM extraction failed ({exc}); used deterministic keyword fallback."
            ],
        }


def merge_stats_node(state: AgentState) -> dict[str, Any]:
    """Deterministically aggregate all postings and batch skill results into MarketStats."""
    cfg = get_settings()
    postings = [
        p if isinstance(p, Posting) else Posting.model_validate(p)
        for p in state.get("postings", [])
    ]
    batch_results = [
        b if isinstance(b, BatchAnalysis) else BatchAnalysis.model_validate(b)
        for b in state.get("batch_results", [])
    ]
    request = state["request"]
    raw_count = state.get("raw_posting_count", len(postings))

    stats = compute_market_stats(
        postings,
        batch_results,
        country_code=request.country_code or "gb",
        currency=request.currency,
        is_limited_data=len(postings) < cfg.min_postings,
        is_sampled=raw_count > cfg.max_postings,
    )

    note = (
        f"Merged stats: total={stats.total_postings}, employers={stats.unique_employers}, "
        f"disclosed_pay={stats.disclosed_salary_count} ({stats.disclosure_rate:.0%}), "
        f"median={stats.salary_median}, top_skill={stats.top_skills[0].skill if stats.top_skills else 'N/A'}."
    )
    return {
        "stats": stats,
        "run_notes": [note],
    }
