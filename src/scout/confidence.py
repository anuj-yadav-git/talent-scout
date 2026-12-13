"""Deterministic confidence tagging and rule-based hiring outlook heuristics."""

from __future__ import annotations

from typing import Literal

from scout.schemas import MarketStats

ConfidenceTag = Literal["High", "Medium", "Low"]
HiringOutlook = Literal["Favourable", "Competitive", "Hard to fill"]


def assign_finding_confidence(
    n_postings: int,
    *,
    is_pay: bool = False,
    disclosure_rate: float = 1.0,
    is_limited_data: bool = False,
    is_sampled: bool = False,
) -> ConfidenceTag:
    """Assign High / Medium / Low confidence strictly by PRD Section 8 thresholds."""
    if n_postings < 10 or is_limited_data or is_sampled:
        return "Low"

    if is_pay:
        if disclosure_rate < 0.20:
            return "Low"
        if n_postings >= 30 and disclosure_rate >= 0.40:
            return "High"
        return "Medium"

    if n_postings >= 30:
        return "High"
    return "Medium"


def compute_hiring_outlook(stats: MarketStats) -> tuple[HiringOutlook, str]:
    """Compute a demand-side hiring outlook hint and one-line rationale.

    Explicitly notes that Adzuna provides demand-side postings only (no candidate supply data).
    """
    if stats.total_postings == 0:
        return (
            "Favourable",
            "Heuristic proxy (demand-side only, no candidate supply data): 0 postings found in current window.",
        )

    postings_per_employer = stats.total_postings / max(1, stats.unique_employers)
    recent_7d = stats.posted_last_7d_share
    avg_skills = stats.avg_skills_per_posting

    pay_spread_ratio = 0.0
    if stats.salary_median and stats.salary_p25 is not None and stats.salary_p75 is not None:
        pay_spread_ratio = (stats.salary_p75 - stats.salary_p25) / max(1.0, stats.salary_median)

    if stats.total_postings >= 25 and recent_7d >= 0.35 and avg_skills >= 3.5:
        return (
            "Hard to fill",
            (
                f"Heuristic proxy (demand-side only, no candidate supply data): high active volume "
                f"({stats.total_postings} postings, {recent_7d:.0%} in last 7d) with {avg_skills:.1f} avg skills/posting."
            ),
        )

    if stats.unique_employers >= 12 and (pay_spread_ratio >= 0.30 or avg_skills >= 3.0):
        return (
            "Competitive",
            (
                f"Heuristic proxy (demand-side only, no candidate supply data): {stats.unique_employers} competing "
                f"employers ({postings_per_employer:.1f} postings/employer) and {avg_skills:.1f} avg skills/posting."
            ),
        )

    return (
        "Favourable",
        (
            f"Heuristic proxy (demand-side only, no candidate supply data): moderate volume "
            f"({stats.total_postings} postings across {stats.unique_employers} employers)."
        ),
    )
