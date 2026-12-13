"""CLI entry point for Talent Market Scout (`python -m scout "Data Analyst, Bangalore"`)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import uuid
from typing import Any

from langgraph.types import Command

from scout.config import validate_startup_config
from scout.graph import build_graph
from scout.render import save_brief_artifacts


def run_cli(
    raw_request: str,
    use_fixtures: bool = False,
    fake_llm: bool = False,
    out_dir: str | None = None,
) -> dict[str, Any]:
    """Run the Talent Scout graph interactively, handling HITL interrupts."""
    if use_fixtures:
        os.environ["USE_FIXTURES"] = "true"
    if fake_llm:
        os.environ["LLM_PROVIDER"] = "fake"

    validate_startup_config()

    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"[thread_id={thread_id}] Running Talent Scout for: {raw_request!r}")
    result = graph.invoke({"raw_request": raw_request}, config=config)

    while "__interrupt__" in result and result["__interrupt__"]:
        interrupt_info = result["__interrupt__"][0]
        payload = getattr(interrupt_info, "value", interrupt_info)
        questions = payload.get("questions", []) if isinstance(payload, dict) else []
        print("\nClarification needed:")
        answers: list[str] = []
        for idx, q in enumerate(questions, start=1):
            ans = input(f"  Q{idx}: {q}\n  > ").strip()
            answers.append(ans)
        result = graph.invoke(Command(resume=answers), config=config)

    brief_md = result.get("brief_markdown", "")
    if brief_md:
        print("\n" + brief_md)
    else:
        print("\n--- Run Summary ---")
        print(f"Filtered Postings: {len(result.get('postings', []))}")

    if out_dir and result.get("brief") and brief_md:
        json_path, md_path = save_brief_artifacts(result["brief"], brief_md, Path(out_dir))
        print(f"Saved artifacts: {json_path}, {md_path}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument(
        "--fixtures",
        action="store_true",
        help="Replay recorded/synthetic fixtures from fixtures/ instead of calling Adzuna.",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="Use offline deterministic LLM mode (LLM_PROVIDER=fake).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional directory to write brief.json, brief.md, and questions.md.",
    )
    args = parser.parse_args()
    run_cli(
        args.request,
        use_fixtures=args.fixtures,
        fake_llm=args.fake_llm,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
