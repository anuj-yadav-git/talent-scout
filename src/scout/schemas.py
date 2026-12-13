"""Pydantic v2 data contracts for Talent Market Scout."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    """Normalized hiring request extracted from user input and clarifications."""

    role: str
    location: str
    country_code: str | None = None
    seniority: str | None = None
    remote_pref: Literal["remote", "onsite", "hybrid", "any"] = "any"
    currency: str | None = None


class ClarityCheck(BaseModel):
    """Result of ambiguity detection on the user's request."""

    is_clear: bool
    ambiguities: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list, max_length=3)


class IntakeResult(BaseModel):
    """Combined structured output for the intake node."""

    request: HiringRequest
    clarity: ClarityCheck
    assumptions: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    """Search strategy passed to fetch_postings."""

    title_variants: list[str] = Field(min_length=1, max_length=6)
    location: str
    country_code: str
    max_days_old: int = 30
    target_postings: int = 150


class Posting(BaseModel):
    """Normalized job posting returned from Adzuna search_jobs."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    created: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    description: str = ""
    url: str | None = None


class PostingSkills(BaseModel):
    """Extracted canonical skills and seniority hint for one posting."""

    posting_id: str
    skills: list[str] = Field(default_factory=list)
    seniority_hint: str | None = None


class BatchAnalysis(BaseModel):
    """Skill extraction output for a batch of postings."""

    items: list[PostingSkills] = Field(default_factory=list)


class SkillStat(BaseModel):
    """Deterministic skill frequency summary."""

    skill: str
    count: int
    pct_postings: float


class EmployerStat(BaseModel):
    """Deterministic employer posting count."""

    employer: str
    count: int


class MarketStats(BaseModel):
    """Deterministic metrics computed in Python from postings and batch skills."""

    total_postings: int
    unique_employers: int
    posted_last_7d_share: float = 0.0
    posted_last_30d_share: float = 0.0
    top_employers: list[EmployerStat] = Field(default_factory=list)
    currency: str | None = None
    disclosed_salary_count: int = 0
    disclosure_rate: float = 0.0
    salary_median: float | None = None
    salary_p25: float | None = None
    salary_p75: float | None = None
    salary_conversions: list[str] = Field(default_factory=list)
    excluded_outliers: int = 0
    top_skills: list[SkillStat] = Field(default_factory=list)
    avg_skills_per_posting: float = 0.0
    is_limited_data: bool = False
    is_sampled: bool = False


class Insight(BaseModel):
    """Evidence-backed market insight with code-assigned confidence."""

    statement: str
    confidence: Literal["High", "Medium", "Low"]
    n_postings: int
    evidence: str


class Recommendations(BaseModel):
    """Actionable hiring recommendations derived from MarketStats."""

    suggested_title: str
    salary_band: str
    top_skills: list[str] = Field(default_factory=list)


class RunNotes(BaseModel):
    """Execution audit log included in the final brief."""

    questions_asked: list[str] = Field(default_factory=list)
    answers: list[str] = Field(default_factory=list)
    postings_analysed: int = 0
    assumptions: list[str] = Field(default_factory=list)
    retries: int = 0
    errors: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final validated market intelligence brief."""

    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    run_notes: RunNotes
