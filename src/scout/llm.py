"""Provider-swappable LLM factory, structured output retry/fallback, and budget tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from scout.config import Settings, get_settings

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass
class LLMUsageTracker:
    """Tracks LLM invocation count and token usage against MAX_LLM_CALLS."""

    max_calls: int = 20
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    notes: list[str] = field(default_factory=list)

    def record_call(self, response: Any = None) -> None:
        self.calls += 1
        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict):
            self.input_tokens += int(usage.get("input_tokens", 0) or 0)
            self.output_tokens += int(usage.get("output_tokens", 0) or 0)

    def check_budget(self) -> None:
        if self.calls >= self.max_calls:
            raise RuntimeError(
                f"LLM call budget exceeded ({self.calls}/{self.max_calls}). "
                "Increase MAX_LLM_CALLS or reduce batch count."
            )


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> BaseChatModel | None:
    """Return a configured LangChain chat model, or None when provider is 'fake'."""
    cfg = settings or get_settings()
    chosen_provider = (provider or cfg.llm_provider).strip().lower()
    chosen_model = (model or cfg.llm_model).strip()

    if chosen_provider == "fake":
        return None

    if chosen_provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=cfg.google_api_key or None,
            temperature=temperature,
        )

    if chosen_provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=chosen_model,
            api_key=cfg.groq_api_key or None,
            temperature=temperature,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{chosen_provider}'. Expected 'google', 'groq', or 'fake'."
    )


def get_fallback_llm(
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> BaseChatModel | None:
    """Return the configured fallback chat model if credentials are available."""
    cfg = settings or get_settings()
    if cfg.llm_provider == "fake" or cfg.fallback_provider == "fake":
        return None
    if cfg.fallback_provider == "groq" and not cfg.groq_api_key:
        return None
    if cfg.fallback_provider == "google" and not cfg.google_api_key:
        return None
    return get_llm(
        provider=cfg.fallback_provider,
        model=cfg.fallback_model,
        temperature=temperature,
        settings=cfg,
    )


def _invoke_once(
    llm: BaseChatModel,
    schema: type[TModel],
    messages: Sequence[BaseMessage],
    tracker: LLMUsageTracker | None,
) -> TModel:
    if tracker is not None:
        tracker.check_budget()
    runnable = llm.with_structured_output(schema)
    result = runnable.invoke(list(messages))
    if tracker is not None:
        tracker.record_call(result)
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)


def _invoke_plain_json_once(
    llm: BaseChatModel,
    schema: type[TModel],
    messages: Sequence[BaseMessage],
    tracker: LLMUsageTracker | None,
) -> TModel:
    if tracker is not None:
        tracker.check_budget()

    json_messages = list(messages) + [
        HumanMessage(
            content=(
                f"Return ONLY a valid JSON object matching the {schema.__name__} schema. "
                "Do not use tool calls and do not wrap the JSON in Markdown."
            )
        )
    ]
    response = llm.invoke(json_messages)
    if tracker is not None:
        tracker.record_call(response)

    content = getattr(response, "content", response)
    if isinstance(content, list):
        text_parts = [
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        ]
        content = "".join(text_parts)
    if not isinstance(content, str):
        content = str(content)

    content = content.strip()
    if content.startswith("```"):
        content = content.strip("`").strip()
        if content.lower().startswith("json"):
            content = content[4:].strip()

    return schema.model_validate(json.loads(content))


def invoke_structured(
    schema: type[TModel],
    messages: Sequence[BaseMessage],
    llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    tracker: LLMUsageTracker | None = None,
) -> TModel:
    """Invoke structured output with error-feedback retry and fallback model."""
    primary = llm if llm is not None else get_llm()
    if primary is None:
        raise RuntimeError("invoke_structured called with no active LLM (provider='fake').")

    try:
        return _invoke_once(primary, schema, messages, tracker)
    except (ValidationError, Exception) as first_err:
        retry_messages = list(messages) + [
            HumanMessage(
                content=(
                    f"Your previous output failed schema validation for {schema.__name__}: "
                    f"{first_err}. Return valid structured output matching the schema."
                )
            )
        ]
        try:
            return _invoke_once(primary, schema, retry_messages, tracker)
        except Exception as retry_err:
            backup = fallback_llm if fallback_llm is not None else get_fallback_llm()
            if backup is None:
                raise retry_err
            try:
                return _invoke_once(backup, schema, retry_messages, tracker)
            except Exception:
                try:
                    return _invoke_plain_json_once(backup, schema, retry_messages, tracker)
                except Exception:
                    raise retry_err
