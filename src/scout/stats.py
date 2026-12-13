"""Deterministic market statistics, salary normalization, and skill aggregation."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import statistics
from typing import Iterable

from scout.schemas import (
    BatchAnalysis,
    EmployerStat,
    MarketStats,
    Posting,
    SkillStat,
)
from scout.skills import canonicalize_skills

_COUNTRY_CURRENCY: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "es": "EUR",
    "it": "EUR",
    "at": "EUR",
    "be": "EUR",
    "ch": "CHF",
    "nz": "NZD",
    "pl": "PLN",
    "za": "ZAR",
    "br": "BRL",
    "mx": "MXN",
}


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation quantile on a sorted non-empty list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def normalize_salary_to_annual(
    posting: Posting,
    currency: str | None,
) -> tuple[float | None, str | None]:
    """Return (annual_midpoint, conversion_note) for non-predicted salaries only."""
    if posting.salary_is_predicted:
        return None, None
    s_min = posting.salary_min
    s_max = posting.salary_max
    if s_min is None and s_max is None:
        return None, None

    if s_min is not None and s_max is not None:
        midpoint = (s_min + s_max) / 2.0
    else:
        midpoint = float(s_min if s_min is not None else s_max)

    if midpoint <= 0:
        return None, None

    curr = (currency or "USD").upper()
    if midpoint < 500:
        annual = midpoint * 2080.0
        return annual, f"[{posting.id}] hourly {midpoint:,.2f} -> {annual:,.0f} {curr}/yr (x2080)"

    monthly_ceiling = 150_000.0 if curr == "INR" else 15_000.0
    if midpoint < monthly_ceiling:
        annual = midpoint * 12.0
        return annual, f"[{posting.id}] monthly {midpoint:,.0f} -> {annual:,.0f} {curr}/yr (x12)"

    return float(midpoint), None


def _filter_iqr_outliers(values: list[float]) -> tuple[list[float], int]:
    if len(values) < 4:
        return sorted(values), 0
    s = sorted(values)
    q1 = _quantile(s, 0.25)
    q3 = _quantile(s, 0.75)
    iqr = q3 - q1
    if iqr <= 0:
        return s, 0
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    kept = [v for v in s if low_fence <= v <= high_fence]
    excluded = len(s) - len(kept)
    return kept, excluded


def compute_market_stats(
    postings: Iterable[Posting],
    batch_results: Iterable[BatchAnalysis] = (),
    *,
    country_code: str = "gb",
    currency: str | None = None,
    is_limited_data: bool = False,
    is_sampled: bool = False,
    reference_now: datetime | None = None,
) -> MarketStats:
    """Compute all demand, compensation, employer, recency, and skill metrics in Python."""
    posting_list = list(postings)
    total = len(posting_list)
    resolved_currency = (currency or _COUNTRY_CURRENCY.get(country_code.lower(), "USD")).upper()

    if total == 0:
        return MarketStats(
            total_postings=0,
            unique_employers=0,
            currency=resolved_currency,
            is_limited_data=True,
            is_sampled=is_sampled,
        )

    # Employers
    employer_counts = Counter(
        (p.company or "Unknown").strip() or "Unknown" for p in posting_list
    )
    unique_employers = len(employer_counts)
    top_employers = [
        EmployerStat(employer=name, count=cnt)
        for name, cnt in employer_counts.most_common(5)
    ]

    # Recency
    now = reference_now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    within_7d = 0
    within_30d = 0
    for p in posting_list:
        if p.created is None:
            continue
        dt = p.created if p.created.tzinfo is not None else p.created.replace(tzinfo=timezone.utc)
        age = now - dt
        if age <= timedelta(days=7):
            within_7d += 1
        if age <= timedelta(days=30):
            within_30d += 1

    # Compensation (real non-predicted salaries only)
    raw_annuals: list[float] = []
    conversions: list[str] = []
    for p in posting_list:
        annual, conv_note = normalize_salary_to_annual(p, resolved_currency)
        if annual is not None:
            raw_annuals.append(annual)
        if conv_note:
            conversions.append(conv_note)

    cleaned_annuals, excluded_outliers = _filter_iqr_outliers(raw_annuals)
    disclosed_count = len(cleaned_annuals)
    disclosure_rate = round(disclosed_count / total, 4)

    salary_median = round(statistics.median(cleaned_annuals), 2) if cleaned_annuals else None
    salary_p25 = round(_quantile(cleaned_annuals, 0.25), 2) if cleaned_annuals else None
    salary_p75 = round(_quantile(cleaned_annuals, 0.75), 2) if cleaned_annuals else None

    # Skills (count once per posting, alias-merged)
    skills_by_id: dict[str, set[str]] = {}
    for batch in batch_results:
        for item in batch.items:
            canon = canonicalize_skills(item.skills)
            skills_by_id.setdefault(item.posting_id, set()).update(canon)

    skill_counter: Counter[str] = Counter()
    total_skill_mentions = 0
    for p in posting_list:
        pset = skills_by_id.get(p.id, set())
        total_skill_mentions += len(pset)
        for sk in pset:
            skill_counter[sk] += 1

    top_skills = [
        SkillStat(
            skill=sk,
            count=cnt,
            pct_postings=round((cnt / total) * 100.0, 1),
        )
        for sk, cnt in skill_counter.most_common(10)
    ]

    return MarketStats(
        total_postings=total,
        unique_employers=unique_employers,
        posted_last_7d_share=round(within_7d / total, 4),
        posted_last_30d_share=round(within_30d / total, 4),
        top_employers=top_employers,
        currency=resolved_currency,
        disclosed_salary_count=disclosed_count,
        disclosure_rate=disclosure_rate,
        salary_median=salary_median,
        salary_p25=salary_p25,
        salary_p75=salary_p75,
        salary_conversions=conversions,
        excluded_outliers=excluded_outliers,
        top_skills=top_skills,
        avg_skills_per_posting=round(total_skill_mentions / total, 2),
        is_limited_data=is_limited_data,
        is_sampled=is_sampled,
    )
