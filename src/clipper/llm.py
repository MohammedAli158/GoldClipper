"""LangChain LLM client for candidate extraction and global ranking."""

from __future__ import annotations

import json
import logging
import math
import numbers
import time
from collections.abc import Mapping
from typing import Any

from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
)
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from .errors import UserError
from .prompts import CANDIDATE_SYSTEM_PROMPT, RANK_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

MAX_RETRIES = 5
BACKOFF_SECONDS = (1, 2, 4, 8, 16)


class Candidate(BaseModel):
    """One candidate clip with absolute timestamps and exact word anchors."""

    start: float
    end: float
    first_word: str = ""
    last_word: str = ""


class CandidateList(BaseModel):
    """The structured response shape for candidate extraction."""

    clips: list[Candidate]


class CandidateScore(BaseModel):
    """One candidate's 1-10 virality score."""

    id: int
    score: float


class RankedClips(BaseModel):
    """The structured response shape for the global ranking pass."""

    scores: list[CandidateScore]


def build_llm(settings: dict) -> ChatOpenAI:
    """Build the ChatOpenAI client from the OpenAI settings."""
    return ChatOpenAI(
        model=settings["OPENAI_MODEL"],
        api_key=settings["OPENAI_API_KEY"],
        base_url=settings.get("OPENAI_BASE_URL") or None,
        temperature=0,
        max_retries=0,
    )


def _strip_markdown_fences(text: str) -> str:
    """Remove a surrounding ```/```json fence from model output."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _items_from(parsed: Any, field: str) -> list:
    if isinstance(parsed, BaseModel):
        items = getattr(parsed, field, None)
    elif isinstance(parsed, Mapping):
        items = parsed.get(field)
    elif isinstance(parsed, list):
        items = parsed
    else:
        items = None
    if not isinstance(items, list):
        raise ValueError(f"LLM output is missing a '{field}' list")
    return items


def _coerce_candidates(parsed: Any) -> list[dict]:
    """Validate candidate output and return plain candidate dicts."""
    items = _items_from(parsed, "clips")
    candidates: list[dict] = []
    for item in items:
        if isinstance(item, BaseModel):
            item = item.model_dump()
        if not isinstance(item, Mapping):
            continue
        start = item.get("start")
        end = item.get("end")
        if not _is_number(start) or not _is_number(end):
            continue
        candidate = {"start": float(start), "end": float(end)}
        for key in ("first_word", "last_word"):
            value = item.get(key, "")
            if isinstance(value, str) and value.strip():
                candidate[key] = value.strip()
        candidates.append(candidate)
    return candidates


def _coerce_scores(parsed: Any) -> list[dict]:
    """Validate ranking output and return plain ``{id, score}`` dicts."""
    items = _items_from(parsed, "scores")
    scores: list[dict] = []
    for item in items:
        if isinstance(item, BaseModel):
            item = item.model_dump()
        if not isinstance(item, Mapping):
            continue
        clip_id = item.get("id")
        score = item.get("score")
        if isinstance(clip_id, bool) or not isinstance(clip_id, int):
            continue
        if not _is_number(score):
            continue
        scores.append({"id": clip_id, "score": float(score)})
    return scores


def _parse_json_text(text: str) -> Any:
    cleaned = _strip_markdown_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output is not valid JSON: {exc}") from None


def _prompt(system_prompt: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=system_prompt),
            ("human", "{input_text}"),
        ]
    )


def _status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status


def _auth_error(exc: Exception) -> bool:
    return isinstance(
        exc, (ModelAuthenticationError, ModelPermissionDeniedError)
    ) or _status_code(exc) in (401, 403)


def _model_not_found(exc: Exception) -> bool:
    return isinstance(exc, ModelNotFoundError) or _status_code(exc) == 404


def _invoke_once(
    llm: Any,
    system_prompt: str,
    input_text: str,
    schema: type[BaseModel],
    coerce,
    config: dict,
) -> list[dict]:
    prompt = _prompt(system_prompt)
    if hasattr(llm, "with_structured_output"):
        chain = prompt | llm.with_structured_output(schema)
        parsed = chain.invoke({"input_text": input_text}, config=config)
        return coerce(parsed)

    chain = prompt | llm | StrOutputParser()
    text = chain.invoke({"input_text": input_text}, config=config)
    return coerce(_parse_json_text(text))


def _call_with_retries(
    llm: Any,
    system_prompt: str,
    input_text: str,
    schema: type[BaseModel],
    coerce,
    run_name: str,
    trace_metadata: dict | None = None,
    sleep=time.sleep,
) -> list[dict]:
    config = {
        "run_name": run_name,
        "metadata": trace_metadata or {},
    }
    last_error: Exception | None = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            return _invoke_once(
                llm, system_prompt, input_text, schema, coerce, config
            )
        except Exception as exc:
            if _auth_error(exc):
                raise UserError(
                    "OpenAI authentication failed. Check OPENAI_API_KEY in .env."
                ) from exc
            if _model_not_found(exc):
                raise UserError(
                    "OpenAI model not found. Check OPENAI_MODEL in .env."
                ) from exc

            last_error = exc
            if attempt >= MAX_RETRIES:
                break

            delay = BACKOFF_SECONDS[attempt]
            logger.warning(
                "LLM call failed (attempt %d/%d): %s. Retrying in %d seconds.",
                attempt + 1,
                MAX_RETRIES + 1,
                exc,
                delay,
            )
            sleep(delay)

    raise UserError(
        f"LLM call failed after {MAX_RETRIES + 1} attempts: {last_error}"
    ) from last_error


def call_candidates(
    llm: Any,
    chunk_text: str,
    trace_metadata: dict | None = None,
    sleep=time.sleep,
) -> list[dict]:
    """Extract candidate clips from one transcript chunk, retrying failures."""
    return _call_with_retries(
        llm,
        CANDIDATE_SYSTEM_PROMPT,
        chunk_text,
        CandidateList,
        _coerce_candidates,
        "clip-candidates",
        trace_metadata,
        sleep,
    )


def call_ranking(
    llm: Any,
    candidates_text: str,
    trace_metadata: dict | None = None,
    sleep=time.sleep,
) -> list[dict]:
    """Rank all candidate clips globally, returning ``{id, score}`` dicts."""
    return _call_with_retries(
        llm,
        RANK_SYSTEM_PROMPT,
        candidates_text,
        RankedClips,
        _coerce_scores,
        "clip-ranking",
        trace_metadata,
        sleep,
    )
