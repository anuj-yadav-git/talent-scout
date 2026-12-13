"""Market brief synthesis node with Python grounding and code-assigned confidence."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from scout.confidence import assign_finding_confidence, compute_hiring_outlook
from scout.llm import LLMUsageTracker, get_llm, invoke_structured
from scout.schemas import (
    HiringRequest,
    Insight,
    MarketBrief,
    MarketStats,
    Recommendations,
    RunNotes,
)
from scout.state import AgentState

_BRIEF_SYSTEM_PROMPT = """You are a talent market analyst writing an evidence-backed hiring brief.
Use ONLY the numbers provided in `MarketStats`. Never invent salaries, counts, or percentages.
- If `disclosed_salary_count == 0`, set `recommendations.salary_band` to "insufficient data" and state pay is unavailable.
- Ground every Insight's `evidence` field in exact metrics from `MarketStats`.
- Use the provided `outlook_hint` for `hiring_outlook`, and in `outlook_reason` explicitly mention it is a demand-side heuristic with no candidate-supply data.
"""


def _format_salary_band(stats: MarketStats) -> str:
    if stats.disclosed_salary_count == 0 or stats.salary_p25 is None or stats.salary_p75 is None:
        return "insufficient data"
    curr = stats.currency or "USD"
    if curr == "INR":
        p25_lpa = stats.salary_p25 / 100_000.0
        p75_lpa = stats.salary_p75 / 100_000.0
        return f"INR {p25_lpa:.1f}-{p75_lpa:.1f} LPA"
    return f"{curr} {stats.salary_p25:,.0f}-{stats.salary_p75:,.0f}"


def _build_deterministic_brief(
    request: HiringRequest,
    stats: MarketStats,
    run_notes_list: list[str],
    questions: list[str],
    answers: list[str],
    retries: int,
) -> MarketBrief:
    outlook, outlook_reason = compute_hiring_outlook(stats)
    salary_band = _format_salary_band(stats)
    top_skill_names = [s.skill for s in stats.top_skills[:5]]

    demand_conf = assign_finding_confidence(
        stats.total_postings,
        is_pay=False,
        is_limited_data=stats.is_limited_data,
        is_sampled=stats.is_sampled,
    )
    pay_conf = assign_finding_confidence(
        stats.total_postings,
        is_pay=True,
        disclosure_rate=stats.disclosure_rate,
        is_limited_data=stats.is_limited_data,
        is_sampled=stats.is_sampled,
    )

    insights: list[Insight] = [
        Insight(
            statement=(
                f"Active demand shows {stats.total_postings} relevant posting(s) across "
                f"{stats.unique_employers} unique employer(s) in {request.location}."
            ),
            confidence=demand_conf,
            n_postings=stats.total_postings,
            evidence=(
                f"total_postings={stats.total_postings}, unique_employers={stats.unique_employers}, "
                f"7d_share={stats.posted_last_7d_share:.0%}"
            ),
        )
    ]

    if stats.disclosed_salary_count > 0 and stats.salary_median is not None:
        insights.append(
            Insight(
                statement=(
                    f"Disclosed non-predicted compensation centers at {stats.currency} {stats.salary_median:,.0f} "
                    f"median (IQR {salary_band}) across {stats.disclosed_salary_count} posting(s)."
                ),
                confidence=pay_conf,
                n_postings=stats.disclosed_salary_count,
                evidence=(
                    f"disclosed={stats.disclosed_salary_count}/{stats.total_postings} "
                    f"({stats.disclosure_rate:.0%}), median={stats.salary_median:,.0f}"
                ),
            )
        )
    else:
        insights.append(
            Insight(
                statement="Employer-disclosed compensation is unavailable for this search.",
                confidence="Low",
                n_postings=stats.total_postings,
                evidence=f"disclosed_salary_count=0/{stats.total_postings}",
            )
        )

    if stats.top_skills:
        lead_skills = ", ".join(f"{s.skill} ({s.pct_postings:.0f}%)" for s in stats.top_skills[:3])
        insights.append(
            Insight(
                statement=f"Most requested capabilities are {lead_skills}.",
                confidence=demand_conf,
                n_postings=stats.total_postings,
                evidence=", ".join(f"{s.skill}={s.count}/{stats.total_postings}" for s in stats.top_skills[:3]),
            )
        )

    limited_prefix = "Limited data: " if stats.is_limited_data else ""
    summary = (
        f"{limited_prefix}Analysed {stats.total_postings} {request.role} posting(s) in {request.location} "
        f"({request.country_code}). Salary disclosure is {stats.disclosure_rate:.0%} "
        f"({stats.disclosed_salary_count} non-predicted posting(s)); median pay is "
        + (f"{stats.currency} {stats.salary_median:,.0f}." if stats.salary_median is not None else "unavailable.")
    )

    assumptions = [n.removeprefix("Assumption: ") for n in run_notes_list if n.startswith("Assumption: ")]
    errors = [n for n in run_notes_list if "error" in n.lower() or "failed" in n.lower()]

    return MarketBrief(
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            suggested_title=request.role,
            salary_band=salary_band,
            top_skills=top_skill_names,
        ),
        hiring_outlook=outlook,
        outlook_reason=outlook_reason,
        run_notes=RunNotes(
            questions_asked=questions,
            answers=answers,
            postings_analysed=stats.total_postings,
            assumptions=assumptions,
            retries=retries,
            errors=errors,
        ),
    )


def _enforce_brief_grounding(
    brief: MarketBrief,
    stats: MarketStats,
    request: HiringRequest,
    run_notes_list: list[str],
    questions: list[str],
    answers: list[str],
    retries: int,
) -> MarketBrief:
    """Enforce deterministic confidence tags, pay guardrails, and exact RunNotes counts."""
    _, rule_reason = compute_hiring_outlook(stats)

    if stats.disclosed_salary_count == 0:
        brief.recommendations.salary_band = "insufficient data"
    elif not brief.recommendations.salary_band:
        brief.recommendations.salary_band = _format_salary_band(stats)

    if not brief.recommendations.top_skills and stats.top_skills:
        brief.recommendations.top_skills = [s.skill for s in stats.top_skills[:5]]

    for insight in brief.insights:
        is_pay = any(tok in insight.statement.lower() or tok in insight.evidence.lower() for tok in ("salary", "pay", "compensation", "lpa", "median", "iqr"))
        insight.confidence = assign_finding_confidence(
            insight.n_postings if insight.n_postings > 0 else stats.total_postings,
            is_pay=is_pay,
            disclosure_rate=stats.disclosure_rate,
            is_limited_data=stats.is_limited_data,
            is_sampled=stats.is_sampled,
        )

    if "supply" not in brief.outlook_reason.lower():
        brief.outlook_reason = f"{brief.outlook_reason.rstrip('.')} ({rule_reason})"

    assumptions = [n.removeprefix("Assumption: ") for n in run_notes_list if n.startswith("Assumption: ")]
    errors = [n for n in run_notes_list if "error" in n.lower() or "failed" in n.lower()]
    brief.run_notes = RunNotes(
        questions_asked=questions,
        answers=answers,
        postings_analysed=stats.total_postings,
        assumptions=assumptions,
        retries=retries,
        errors=errors,
    )
    return brief


def write_brief_node(
    state: AgentState,
    llm: BaseChatModel | None = None,
    tracker: LLMUsageTracker | None = None,
) -> dict[str, Any]:
    """Synthesize a validated MarketBrief grounded in MarketStats."""
    stats = state["stats"]
    request = state["request"]
    run_notes_list = list(state.get("run_notes", []))
    questions = list(state.get("questions", []))
    answers = list(state.get("answers", []))
    retries = int(state.get("fetch_attempts", 0))

    active_llm = llm if llm is not None else get_llm()
    if active_llm is None:
        brief = _build_deterministic_brief(
            request, stats, run_notes_list, questions, answers, retries
        )
        return {"brief": brief}

    outlook_hint, outlook_reason = compute_hiring_outlook(stats)
    messages = [
        SystemMessage(content=_BRIEF_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"HiringRequest: {request.model_dump_json()}\n"
                f"MarketStats: {stats.model_dump_json()}\n"
                f"Suggested salary_band: {_format_salary_band(stats)}\n"
                f"outlook_hint: {outlook_hint} ({outlook_reason})\n"
                f"Run notes: {run_notes_list}"
            )
        ),
    ]

    try:
        brief = invoke_structured(MarketBrief, messages, llm=active_llm, tracker=tracker)
        brief = _enforce_brief_grounding(
            brief, stats, request, run_notes_list, questions, answers, retries
        )
        return {"brief": brief}
    except Exception as exc:
        brief = _build_deterministic_brief(
            request, stats, run_notes_list, questions, answers, retries
        )
        return {
            "brief": brief,
            "run_notes": [f"Brief LLM generation failed ({exc}); used deterministic brief fallback."],
        }
