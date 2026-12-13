"""Render MarketBrief to Markdown and JSON artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scout.schemas import HiringRequest, MarketBrief, MarketStats
from scout.state import AgentState


def render_brief_markdown(
    brief: MarketBrief,
    stats: MarketStats,
    request: HiringRequest | None = None,
) -> str:
    """Format a validated MarketBrief and MarketStats into readable Markdown."""
    title_role = request.role if request else brief.recommendations.suggested_title
    title_loc = request.location if request else "Target Market"

    lines: list[str] = [
        f"# Talent Market Brief: {title_role} ({title_loc})",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Market Snapshot",
        "| Metric | Value |",
        "|---|---|",
        f"| Relevant Postings Analysed | {stats.total_postings} |",
        f"| Unique Employers | {stats.unique_employers} |",
        f"| Posted Last 7 Days | {stats.posted_last_7d_share:.0%} |",
        f"| Posted Last 30 Days | {stats.posted_last_30d_share:.0%} |",
        f"| Real Salary Disclosure Rate | {stats.disclosure_rate:.0%} ({stats.disclosed_salary_count}/{stats.total_postings}) |",
    ]

    if stats.salary_median is not None and stats.salary_p25 is not None and stats.salary_p75 is not None:
        curr = stats.currency or "USD"
        lines.append(
            f"| Annual Compensation (P25 / Median / P75) | "
            f"{curr} {stats.salary_p25:,.0f} / {stats.salary_median:,.0f} / {stats.salary_p75:,.0f} |"
        )
    else:
        lines.append("| Annual Compensation | Insufficient non-predicted salary data |")

    lines.extend(["", "## Top Skills", "| Skill | Postings | Share |", "|---|---|---|"])
    if stats.top_skills:
        for sk in stats.top_skills:
            lines.append(f"| {sk.skill} | {sk.count} | {sk.pct_postings:.1f}% |")
    else:
        lines.append("| None extracted | 0 | 0.0% |")

    lines.extend(["", "## Top Employers", "| Employer | Postings |", "|---|---|"])
    if stats.top_employers:
        for emp in stats.top_employers:
            lines.append(f"| {emp.employer} | {emp.count} |")
    else:
        lines.append("| None | 0 |")

    lines.extend(["", "## Key Insights"])
    for ins in brief.insights:
        lines.append(
            f"- **[{ins.confidence} | n={ins.n_postings}]** {ins.statement} _(Evidence: {ins.evidence})_"
        )

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Title:** {brief.recommendations.suggested_title}",
            f"- **Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills:** {', '.join(brief.recommendations.top_skills) if brief.recommendations.top_skills else 'N/A'}",
            "",
            "## Hiring Outlook",
            f"**{brief.hiring_outlook}** — {brief.outlook_reason}",
            "",
            "## Run Notes",
            f"- **Postings Analysed:** {brief.run_notes.postings_analysed}",
            f"- **Broaden Retries:** {brief.run_notes.retries}",
            f"- **Questions Asked:** {brief.run_notes.questions_asked or 'None'}",
            f"- **Answers:** {brief.run_notes.answers or 'None'}",
            f"- **Assumptions:** {brief.run_notes.assumptions or 'None'}",
            f"- **Errors:** {brief.run_notes.errors or 'None'}",
        ]
    )
    return "\n".join(lines) + "\n"


def save_brief_artifacts(
    brief: MarketBrief,
    markdown: str,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write `brief.json`, `brief.md`, and optional `questions.md` to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "brief.json"
    md_path = output_dir / "brief.md"
    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")

    q_lines = ["# Clarification Q&A", ""]
    if brief.run_notes.questions_asked:
        for idx, q in enumerate(brief.run_notes.questions_asked, start=1):
            ans = (
                brief.run_notes.answers[idx - 1]
                if idx - 1 < len(brief.run_notes.answers)
                else "(no answer)"
            )
            q_lines.append(f"**Q{idx}:** {q}")
            q_lines.append(f"**A{idx}:** {ans}")
            q_lines.append("")
    else:
        q_lines.append("No clarification questions were needed (clear request).")
        q_lines.append("")
    (output_dir / "questions.md").write_text("\n".join(q_lines), encoding="utf-8")

    return json_path, md_path


def render_node(state: AgentState) -> dict[str, Any]:
    """LangGraph node that renders `brief` into `brief_markdown`."""
    brief = state["brief"]
    stats = state["stats"]
    request = state.get("request")
    markdown = render_brief_markdown(brief, stats, request=request)
    return {
        "brief_markdown": markdown,
        "run_notes": ["Rendered MarketBrief to Markdown and JSON-ready schema."],
    }
