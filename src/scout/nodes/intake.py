"""Intake and ambiguity detection node."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import SUPPORTED_ADZUNA_COUNTRIES
from scout.llm import LLMUsageTracker, get_llm, invoke_structured
from scout.schemas import ClarityCheck, HiringRequest, IntakeResult
from scout.state import AgentState

_AMBIGUOUS_GENERIC_ROLES = {
    "engineer",
    "developer",
    "analyst",
    "manager",
    "consultant",
    "designer",
    "architect",
    "specialist",
    "intern",
    "associate",
}

_BROAD_LOCATIONS = {
    "texas": "us",
    "tx": "us",
    "california": "us",
    "ca": "us",
    "florida": "us",
    "new york state": "us",
    "india": "in",
    "uk": "gb",
    "united kingdom": "gb",
    "usa": "us",
    "united states": "us",
    "us": "us",
}

_CITY_COUNTRY_MAP: dict[str, tuple[str, str]] = {
    "bangalore": ("in", "INR"),
    "bengaluru": ("in", "INR"),
    "mumbai": ("in", "INR"),
    "delhi": ("in", "INR"),
    "hyderabad": ("in", "INR"),
    "pune": ("in", "INR"),
    "chennai": ("in", "INR"),
    "austin": ("us", "USD"),
    "dallas": ("us", "USD"),
    "houston": ("us", "USD"),
    "san francisco": ("us", "USD"),
    "new york": ("us", "USD"),
    "seattle": ("us", "USD"),
    "london": ("gb", "GBP"),
    "manchester": ("gb", "GBP"),
    "singapore": ("sg", "SGD"),
    "toronto": ("ca", "CAD"),
    "sydney": ("au", "AUD"),
}

_VAGUE_ANSWER_TOKENS = {"", "any", "anything", "whatever", "idk", "not sure", "dont know", "don't know", "n/a", "na"}

_INTAKE_SYSTEM_PROMPT = """You are a talent market research intake parser.
Extract a structured HiringRequest and ClarityCheck from the user's hiring request (and any clarification answers).

Rules:
- Supported Adzuna country codes: {countries}.
- Mark `is_clear = False` with 1-3 crisp `questions` ONLY when critical search dimensions are ambiguous:
  1) Generic role (e.g. "Engineer", "Analyst", "Manager" without discipline),
  2) Overly broad location (e.g. an entire large state or country when a metro/city vs region matters),
  3) Unsupported Adzuna country (tell the user it is unsupported and ask for a supported alternative).
- If the request names a clear role and city/market (e.g. "Data Analyst, Bangalore"), mark `is_clear = True` and leave `questions` empty.
- If clarification answers have been provided, merge them into `request`. If answers remain vague on round 1, ask 1-2 sharper follow-up questions.
- On round 2 (`clarify_rounds >= 2`), set `is_clear = True`, fill sensible defaults, and list explicit `assumptions`.
"""


def _infer_country_currency(location: str) -> tuple[str | None, str | None]:
    loc_l = location.lower()
    for city, (cc, curr) in _CITY_COUNTRY_MAP.items():
        if city in loc_l:
            return cc, curr
    for region, cc in _BROAD_LOCATIONS.items():
        if re.search(rf"\b{re.escape(region)}\b", loc_l):
            curr = {"us": "USD", "in": "INR", "gb": "GBP"}.get(cc)
            return cc, curr
    return None, None


def _is_vague_answers(answers: list[str]) -> bool:
    if not answers:
        return True
    meaningful = [a.strip() for a in answers if a.strip().lower() not in _VAGUE_ANSWER_TOKENS and len(a.strip()) >= 3]
    return len(meaningful) == 0


def _deterministic_intake(
    raw_request: str,
    questions: list[str],
    answers: list[str],
    clarify_rounds: int,
) -> IntakeResult:
    parts = [p.strip() for p in re.split(r"[,|\n]+", raw_request) if p.strip()]
    role = parts[0] if parts else raw_request.strip()
    location = ", ".join(parts[1:]) if len(parts) > 1 else ""

    country_code, currency = _infer_country_currency(location or raw_request)
    seniority: str | None = None
    remote_pref = "any"

    if answers:
        if _is_vague_answers(answers):
            if clarify_rounds < 2:
                return IntakeResult(
                    request=HiringRequest(
                        role=role or "Software Engineer",
                        location=location or "United States",
                        country_code=country_code or "us",
                        seniority=seniority,
                        remote_pref=remote_pref,
                        currency=currency,
                    ),
                    clarity=ClarityCheck(
                        is_clear=False,
                        ambiguities=["Clarification answer was too broad to narrow the search."],
                        questions=[
                            "Please name a specific role title (e.g., Software Engineer, Data Engineer) or say 'general software'.",
                            "Please specify a target city (e.g., Austin, TX) or confirm statewide search.",
                        ],
                    ),
                    assumptions=[],
                )
            # Round 2+ with vague answers: proceed with explicit defaults
            resolved_role = "Software Engineer" if role.lower() in _AMBIGUOUS_GENERIC_ROLES else role
            resolved_loc = location or "Austin, TX"
            cc, curr = _infer_country_currency(resolved_loc)
            return IntakeResult(
                request=HiringRequest(
                    role=resolved_role,
                    location=resolved_loc,
                    country_code=cc or country_code or "us",
                    seniority="Mid-Senior",
                    remote_pref=remote_pref,
                    currency=curr or currency or "USD",
                ),
                clarity=ClarityCheck(is_clear=True, ambiguities=[], questions=[]),
                assumptions=[
                    f"Clarification remained vague after {clarify_rounds} rounds; defaulted '{role}' to '{resolved_role}' in '{resolved_loc}'."
                ],
            )

        # Concrete answers provided: merge them cleanly
        joined = " ".join(answers)
        joined_l = joined.lower()
        for level in ("junior", "entry", "mid", "senior", "staff", "lead", "principal"):
            if level in joined_l:
                seniority = level.title()
                break
        if "remote" in joined_l:
            remote_pref = "remote"
        elif "hybrid" in joined_l:
            remote_pref = "hybrid"
        elif "onsite" in joined_l or "on-site" in joined_l:
            remote_pref = "onsite"

        # Update role if answer gives a specific discipline
        if role.lower() in _AMBIGUOUS_GENERIC_ROLES and answers:
            first_ans = answers[0].strip()
            if first_ans and first_ans.lower() not in _VAGUE_ANSWER_TOKENS:
                role = first_ans if role.lower() in first_ans.lower() else f"{first_ans} {role}"

        # Update location if a specific city is mentioned in answers
        for city, (cc, curr) in _CITY_COUNTRY_MAP.items():
            if city in joined_l:
                location = city.title()
                country_code, currency = cc, curr
                break

        return IntakeResult(
            request=HiringRequest(
                role=role,
                location=location or "Remote",
                country_code=country_code or "us",
                seniority=seniority,
                remote_pref=remote_pref,
                currency=currency,
            ),
            clarity=ClarityCheck(is_clear=True, ambiguities=[], questions=[]),
            assumptions=[],
        )

    # Initial pass (no answers yet)
    ambiguities: list[str] = []
    out_questions: list[str] = []

    role_words = [w.lower() for w in re.findall(r"[A-Za-z]+", role)]
    if not role or (len(role_words) == 1 and role_words[0] in _AMBIGUOUS_GENERIC_ROLES):
        ambiguities.append(f"Role '{role}' is too generic.")
        out_questions.append(
            f"Which specific {role or 'role'} discipline are you hiring for (e.g., Software, Data, Mechanical)?"
        )

    loc_l = location.lower().strip()
    if not loc_l:
        ambiguities.append("Location is missing.")
        out_questions.append("Which city or region should we search in?")
    elif loc_l in _BROAD_LOCATIONS:
        ambiguities.append(f"Location '{location}' is broad.")
        out_questions.append(
            f"Should we focus on a specific city in {location} (e.g., Austin or Dallas) or search the whole region?"
        )

    if country_code is None and location:
        # Check for unsupported country names
        for unsupported in ("japan", "tokyo", "korea", "seoul", "dubai", "uae", "china"):
            if unsupported in raw_request.lower():
                ambiguities.append(f"Location '{location}' is outside supported Adzuna countries.")
                out_questions.append(
                    f"Adzuna does not support '{location}'. Which supported market should we use (e.g., us, gb, in, sg, au)?"
                )
                break

    if ambiguities and clarify_rounds < 2:
        if len(out_questions) < 3 and seniority is None:
            out_questions.append("What seniority level are you targeting (Junior, Mid, Senior, or Any)?")
        return IntakeResult(
            request=HiringRequest(
                role=role,
                location=location,
                country_code=country_code,
                seniority=seniority,
                remote_pref=remote_pref,
                currency=currency,
            ),
            clarity=ClarityCheck(
                is_clear=False,
                ambiguities=ambiguities,
                questions=out_questions[:3],
            ),
            assumptions=[],
        )

    return IntakeResult(
        request=HiringRequest(
            role=role,
            location=location,
            country_code=country_code or "gb",
            seniority=seniority,
            remote_pref=remote_pref,
            currency=currency,
        ),
        clarity=ClarityCheck(is_clear=True, ambiguities=[], questions=[]),
        assumptions=[],
    )


def intake_node(
    state: AgentState,
    llm: BaseChatModel | None = None,
    tracker: LLMUsageTracker | None = None,
) -> dict[str, Any]:
    """Parse raw request into HiringRequest and determine whether clarification is needed."""
    raw_request = state.get("raw_request", "").strip()
    questions = state.get("questions", [])
    answers = state.get("answers", [])
    clarify_rounds = state.get("clarify_rounds", 0)
    notes: list[str] = []

    active_llm = llm if llm is not None else get_llm()
    if active_llm is None:
        result = _deterministic_intake(raw_request, questions, answers, clarify_rounds)
    else:
        try:
            prompt_parts = [f"Raw hiring request: {raw_request}", f"Clarify rounds so far: {clarify_rounds}"]
            if questions:
                prompt_parts.append(f"Questions asked: {questions}")
            if answers:
                prompt_parts.append(f"User answers: {answers}")
            messages = [
                SystemMessage(
                    content=_INTAKE_SYSTEM_PROMPT.format(
                        countries=", ".join(sorted(SUPPORTED_ADZUNA_COUNTRIES))
                    )
                ),
                HumanMessage(content="\n".join(prompt_parts)),
            ]
            result = invoke_structured(IntakeResult, messages, llm=active_llm, tracker=tracker)
        except Exception as exc:
            result = _deterministic_intake(raw_request, questions, answers, clarify_rounds)
            notes = [f"Intake LLM failed ({exc}); used deterministic intake fallback."]
    cc = (result.request.country_code or "").lower()
    if cc and cc not in SUPPORTED_ADZUNA_COUNTRIES and clarify_rounds < 2:
        result.clarity.is_clear = False
        if not result.clarity.questions:
            result.clarity.questions = [
                f"Country '{cc}' is not supported by Adzuna. Please choose one of: {', '.join(sorted(SUPPORTED_ADZUNA_COUNTRIES))}."
            ]
        notes.append(f"Unsupported Adzuna country code detected: '{cc}'.")

    needs_clarification = not result.clarity.is_clear
    if clarify_rounds >= 2 and needs_clarification:
        needs_clarification = False
        notes.append(
            "Proceeding after 2 clarification rounds with best-effort assumptions."
        )

    for assumption in result.assumptions:
        notes.append(f"Assumption: {assumption}")

    out: dict[str, Any] = {
        "request": result.request,
        "needs_clarification": needs_clarification,
        "run_notes": notes,
    }
    if needs_clarification:
        out["questions"] = result.clarity.questions[:3]
    return out
