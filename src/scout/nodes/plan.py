"""Search planning node producing SearchPlan from HiringRequest."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import SUPPORTED_ADZUNA_COUNTRIES, get_settings
from scout.llm import LLMUsageTracker, get_llm, invoke_structured
from scout.schemas import HiringRequest, SearchPlan
from scout.state import AgentState

_PLAN_SYSTEM_PROMPT = """You design focused job-board search plans for Adzuna.
Given a normalized HiringRequest, return a SearchPlan with:
- 2 to 4 concise `title_variants` relevant to the target role
- `location`: concise city/region string suitable for Adzuna's `where` parameter
- `country_code`: valid 2-letter Adzuna country code
- `max_days_old`: 30 by default
- `target_postings`: target posting count (up to MAX_POSTINGS)
"""


def _deterministic_plan(request: HiringRequest, target_postings: int) -> SearchPlan:
    role = request.role.strip()
    role_l = role.lower()

    if "data analyst" in role_l:
        variants = ["Data Analyst", "Business Data Analyst", "Product Data Analyst", "Senior Data Analyst"]
    elif "software engineer" in role_l:
        variants = ["Software Engineer", "Backend Engineer", "Full Stack Engineer", "Senior Software Engineer"]
    else:
        variants = [role, f"Senior {role}"]

    country = (request.country_code or "gb").lower()
    if country not in SUPPORTED_ADZUNA_COUNTRIES:
        country = "gb"

    return SearchPlan(
        title_variants=variants,
        location=request.location,
        country_code=country,
        max_days_old=30,
        target_postings=target_postings,
    )


def plan_search_node(
    state: AgentState,
    llm: BaseChatModel | None = None,
    tracker: LLMUsageTracker | None = None,
) -> dict[str, Any]:
    """Generate a SearchPlan from the clarified HiringRequest."""
    cfg = get_settings()
    request = state["request"]
    fallback_note = ""

    active_llm = llm if llm is not None else get_llm()
    if active_llm is None:
        plan = _deterministic_plan(request, target_postings=cfg.max_postings)
    else:
        try:
            messages = [
                SystemMessage(content=_PLAN_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"HiringRequest: {request.model_dump_json()}\n"
                        f"MAX_POSTINGS={cfg.max_postings}"
                    )
                ),
            ]
            plan = invoke_structured(SearchPlan, messages, llm=active_llm, tracker=tracker)
            plan.target_postings = min(plan.target_postings, cfg.max_postings)
        except Exception as exc:
            plan = _deterministic_plan(request, target_postings=cfg.max_postings)
            fallback_note = f"Search-plan LLM failed ({exc}); used deterministic planning fallback."
        else:
            fallback_note = ""

    note = (
        f"Search plan: variants={plan.title_variants}, where='{plan.location}', "
        f"country='{plan.country_code}', max_days_old={plan.max_days_old}."
    )
    return {
        "plan": plan,
        "run_notes": [note] + ([fallback_note] if fallback_note else []),
    }
