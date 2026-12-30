"""Tests for the LangChain LLM calls and their retry/backoff behaviour."""

import pytest
from langchain_core.exceptions import ModelAuthenticationError
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from clipper.errors import UserError
from clipper.llm import (
    Candidate,
    CandidateList,
    CandidateScore,
    RankedClips,
    build_llm,
    call_candidates,
    call_ranking,
)


class _FakeStructuredRunnable(Runnable):
    def __init__(self, outcomes: list, configs: list) -> None:
        self._outcomes = outcomes
        self._configs = configs

    def invoke(self, input, config=None, **kwargs):
        self._configs.append(config)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _FakeLLM(Runnable):
    def __init__(self, outcomes: list) -> None:
        self._outcomes = list(outcomes)
        self.configs: list = []
        self.structured_schema = None

    def with_structured_output(self, schema):
        self.structured_schema = schema
        return _FakeStructuredRunnable(self._outcomes, self.configs)

    def invoke(self, input, config=None, **kwargs):
        raise AssertionError("the text parser must not be used for this fake")


class _FakeTextRunnable(Runnable):
    def __init__(self, text: str) -> None:
        self._text = text
        self.configs: list = []

    def invoke(self, input, config=None, **kwargs):
        self.configs.append(config)
        return AIMessage(content=self._text)


def _candidate_list(start: float = 1.0, end: float = 30.0) -> CandidateList:
    return CandidateList(
        clips=[
            Candidate(start=start, end=end, first_word="hey", last_word="bye")
        ]
    )


def _ranked_clips(clip_id: int = 0, score: float = 9.0) -> RankedClips:
    return RankedClips(scores=[CandidateScore(id=clip_id, score=score)])


def test_candidates_success_first_try():
    llm = _FakeLLM([_candidate_list()])
    delays: list[int] = []

    result = call_candidates(llm, "[1.00-30.00] hello", sleep=delays.append)

    assert result == [
        {
            "start": 1.0,
            "end": 30.0,
            "first_word": "hey",
            "last_word": "bye",
        }
    ]
    assert delays == []
    assert llm.structured_schema is CandidateList
    assert llm.configs[0]["metadata"] == {}


def test_ranking_success_first_try():
    llm = _FakeLLM([_ranked_clips(clip_id=2, score=8.5)])

    result = call_ranking(llm, "id 2: hello", sleep=lambda _: None)

    assert result == [{"id": 2, "score": 8.5}]
    assert llm.structured_schema is RankedClips
    assert llm.configs[0]["metadata"] == {}


def test_fails_twice_then_succeeds_with_exact_backoff():
    llm = _FakeLLM(
        [RuntimeError("boom"), RuntimeError("boom"), _candidate_list()]
    )
    delays: list[int] = []

    result = call_candidates(llm, "[1.00-30.00] hello", sleep=delays.append)

    assert result == [
        {
            "start": 1.0,
            "end": 30.0,
            "first_word": "hey",
            "last_word": "bye",
        }
    ]
    assert delays == [1, 2]


def test_fenced_json_is_parsed_by_the_candidates_text_parser():
    llm = _FakeTextRunnable(
        '```json\n{"clips": [{"start": 3, "end": 40, "first_word": "hi", '
        '"last_word": "there"}]}\n```'
    )

    result = call_candidates(llm, "[3.00-40.00] hi", sleep=lambda _: None)

    assert result == [
        {
            "start": 3.0,
            "end": 40.0,
            "first_word": "hi",
            "last_word": "there",
        }
    ]


def test_direct_json_array_is_accepted_for_ranking():
    llm = _FakeTextRunnable('[{"id": 0, "score": 8}]')

    result = call_ranking(llm, "id 0: hi", sleep=lambda _: None)

    assert result == [{"id": 0, "score": 8.0}]


def test_schema_invalid_output_is_retried():
    llm = _FakeLLM([{"clips": "not-a-list"}, _candidate_list()])
    delays: list[int] = []

    result = call_candidates(llm, "[1.00-30.00] hello", sleep=delays.append)

    assert result[0]["start"] == 1.0
    assert delays == [1]


def test_five_retries_exhausted_raises_user_error():
    llm = _FakeLLM([RuntimeError("boom") for _ in range(6)])
    delays: list[int] = []

    with pytest.raises(UserError):
        call_candidates(llm, "[1.00-30.00] hello", sleep=delays.append)

    assert delays == [1, 2, 4, 8, 16]


def test_auth_error_is_not_retried():
    llm = _FakeLLM([ModelAuthenticationError("bad key")])
    delays: list[int] = []

    with pytest.raises(UserError) as excinfo:
        call_candidates(llm, "[1.00-30.00] hello", sleep=delays.append)

    assert delays == []
    assert "OPENAI_API_KEY" in str(excinfo.value)


def test_trace_metadata_is_passed_to_invoke():
    llm = _FakeLLM([_candidate_list()])
    metadata = {"video_id": "video-1", "chunk_index": 3}

    call_candidates(
        llm, "[1.00-30.00] hello", trace_metadata=metadata, sleep=lambda _: None
    )

    assert llm.configs[0]["metadata"] == metadata


def test_build_llm_uses_settings_and_disables_sdk_retries():
    llm = build_llm(
        {
            "OPENAI_MODEL": "test-model",
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": "",
        }
    )

    assert llm.model_name == "test-model"
    assert llm.temperature == 0
    assert llm.max_retries == 0
    assert llm.openai_api_base is None
    assert llm.openai_api_key.get_secret_value() == "test-key"
