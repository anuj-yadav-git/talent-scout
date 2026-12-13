"""Deterministic deduplication and title-relevance filtering node."""

from __future__ import annotations

import re
from typing import Any

from scout.schemas import Posting
from scout.state import AgentState

_STOPWORDS = {"and", "or", "the", "a", "an", "in", "of", "for", "with", "to", "i", "ii", "iii", "sr", "jr"}


def _norm_text(value: str | None) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", value.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _tokenize_title(value: str) -> set[str]:
    tokens = {tok for tok in _norm_text(value).split() if tok and tok not in _STOPWORDS}
    return tokens


def _is_relevant_title(posting_title: str, title_variants: list[str]) -> bool:
    norm_title = _norm_text(posting_title)
    title_tokens = _tokenize_title(posting_title)
    if not title_tokens:
        return False

    for variant in title_variants:
        norm_var = _norm_text(variant)
        if not norm_var:
            continue
        if norm_var in norm_title:
            return True
        var_tokens = _tokenize_title(variant)
        if var_tokens and var_tokens.issubset(title_tokens):
            return True
    return False


def dedupe_filter_node(state: AgentState) -> dict[str, Any]:
    """Deduplicate by id and normalized (title, company, location), then filter by relevance."""
    raw_postings = [
        p if isinstance(p, Posting) else Posting.model_validate(p)
        for p in state.get("postings", [])
    ]
    plan = state.get("plan")
    title_variants = plan.title_variants if plan else [state["request"].role]

    seen_ids: set[str] = set()
    seen_signatures: set[tuple[str, str, str]] = set()
    deduped: list[Posting] = []
    dropped_duplicates = 0

    for posting in raw_postings:
        if posting.id and posting.id in seen_ids:
            dropped_duplicates += 1
            continue
        sig = (
            _norm_text(posting.title),
            _norm_text(posting.company),
            _norm_text(posting.location),
        )
        if sig in seen_signatures:
            dropped_duplicates += 1
            continue

        if posting.id:
            seen_ids.add(posting.id)
        seen_signatures.add(sig)
        deduped.append(posting)

    relevant: list[Posting] = []
    dropped_irrelevant = 0
    for posting in deduped:
        if _is_relevant_title(posting.title, title_variants):
            relevant.append(posting)
        else:
            dropped_irrelevant += 1

    note = (
        f"Dedupe & relevance filter: raw={len(raw_postings)}, "
        f"dropped_duplicates={dropped_duplicates}, dropped_irrelevant={dropped_irrelevant}, "
        f"kept={len(relevant)}."
    )
    return {
        "postings": relevant,
        "raw_posting_count": len(raw_postings),
        "dropped_duplicates": dropped_duplicates,
        "dropped_irrelevant": dropped_irrelevant,
        "run_notes": [note],
    }
