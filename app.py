"""Minimal Streamlit UI for Talent Market Scout with LangGraph HITL pause/resume."""

from __future__ import annotations

import os
import uuid

import streamlit as st
from langgraph.types import Command

from scout.config import get_settings, validate_startup_config
from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", layout="centered")
st.title("Talent Market Scout")
st.caption("Evidence-backed hiring market brief powered by LangGraph + Adzuna.")

settings = get_settings()

with st.sidebar:
    st.header("Runtime Mode")
    use_fixtures = st.checkbox(
        "Use offline fixtures (no Adzuna calls)",
        value=settings.use_fixtures or not bool(settings.adzuna_app_id),
    )
    use_fake_llm = st.checkbox(
        "Use offline deterministic LLM",
        value=(
            settings.use_fixtures
            or settings.llm_provider == "fake"
            or not bool(settings.google_api_key)
        ),
    )
    st.markdown("---")
    st.markdown(
        "**Note:** `MemorySaver` keeps thread state in RAM for the current session."
    )

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "result" not in st.session_state:
    st.session_state.result = None

raw_request = st.text_input(
    "Hiring request",
    placeholder="e.g., Data Analyst, Bangalore  or  Engineer, Texas",
)

if st.button("Run Scout", type="primary", disabled=not raw_request.strip()):
    os.environ["USE_FIXTURES"] = "true" if use_fixtures else "false"
    if use_fake_llm:
        os.environ["LLM_PROVIDER"] = "fake"
    else:
        os.environ["LLM_PROVIDER"] = settings.llm_provider if settings.llm_provider != "fake" else "google"

    try:
        validate_startup_config()
    except RuntimeError as exc:
        st.error(str(exc))
    else:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.graph = build_graph()
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Running Talent Scout..."):
            st.session_state.result = st.session_state.graph.invoke(
                {"raw_request": raw_request.strip()},
                config=config,
            )

result = st.session_state.result

if result and "__interrupt__" in result and result["__interrupt__"]:
    interrupt_info = result["__interrupt__"][0]
    payload = getattr(interrupt_info, "value", interrupt_info)
    questions = payload.get("questions", []) if isinstance(payload, dict) else []

    st.info("Clarification needed before searching job postings:")
    with st.form("clarify_form"):
        answers: list[str] = []
        for idx, question in enumerate(questions, start=1):
            ans = st.text_input(f"Q{idx}: {question}", key=f"clarify_q_{idx}")
            answers.append(ans.strip())
        submitted = st.form_submit_button("Submit Answers")

    if submitted:
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        with st.spinner("Resuming workflow..."):
            st.session_state.result = st.session_state.graph.invoke(
                Command(resume=answers),
                config=config,
            )
        st.rerun()

elif result and result.get("brief_markdown"):
    with st.expander("Run Notes & Traceability", expanded=False):
        st.caption(f"Thread ID: `{st.session_state.thread_id}`")
        for note in result.get("run_notes", []):
            st.write(f"- {note}")

    st.markdown(result["brief_markdown"])

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download Markdown (brief.md)",
            data=result["brief_markdown"],
            file_name="brief.md",
            mime="text/markdown",
        )
    with col2:
        brief_json = result["brief"].model_dump_json(indent=2)
        st.download_button(
            "Download JSON (brief.json)",
            data=brief_json,
            file_name="brief.json",
            mime="application/json",
        )
