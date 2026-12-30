"""Tests for two-pass clip selection, validation, caching and empty results."""

import json

import pytest

from clipper.errors import UserError
from clipper.selection import (
    EMPTY_NOTICE,
    _choose,
    overlaps,
    passes_hard_filters,
    select_clips,
    validate_clips,
)


def _clip(start, end, content="text"):
    return {"start": start, "end": end, "content": content}


SEGMENTS = [
    {"start": 0.0, "end": 0.5, "text": "Hello"},
    {"start": 29.0, "end": 29.5, "text": "world"},
    {"start": 100.0, "end": 100.5, "text": "Another"},
    {"start": 130.0, "end": 130.5, "text": "idea"},
]
WORDS = [
    {"word": "Hello", "start": 0.0, "end": 0.5},
    {"word": "world", "start": 29.0, "end": 29.5},
    {"word": "Another", "start": 100.0, "end": 100.5},
    {"word": "idea", "start": 130.0, "end": 130.5},
]


def test_validate_clamps_both_timestamps_into_the_video_range():
    clips = validate_clips([_clip(-5, 120, "hello")], video_duration=100)

    assert clips == [{"start": 0.0, "end": 100.0, "content": "hello"}]


def test_validate_keeps_a_clip_that_only_partly_overhangs():
    clips = validate_clips([_clip(90, 130, "tail")], video_duration=100)

    assert clips == [{"start": 90.0, "end": 100.0, "content": "tail"}]


@pytest.mark.parametrize(
    "start,end",
    [
        (-10, -1),
        (120, 130),
        (5, 5),
        (8, 3),
    ],
)
def test_validate_discards_items_invalid_after_clamping(start, end):
    assert validate_clips([_clip(start, end)], video_duration=100) == []


@pytest.mark.parametrize(
    "start,end",
    [
        ("1.0", 2.0),
        (1.0, "2.0"),
        (True, 2.0),
        (1.0, False),
        (None, 2.0),
        (float("nan"), 2.0),
        (1.0, float("inf")),
    ],
)
def test_validate_rejects_non_numeric_timestamps(start, end):
    assert validate_clips([_clip(start, end)], video_duration=100) == []


def test_validate_discards_non_objects_but_keeps_the_rest():
    items = [None, "nope", _clip(1, 2, "keep"), 42]

    assert validate_clips(items, video_duration=100) == [
        {"start": 1.0, "end": 2.0, "content": "keep"}
    ]


def test_validate_carries_optional_word_anchors():
    items = [
        {
            "start": 1,
            "end": 2,
            "content": "x",
            "first_word": "But",
            "last_word": "done",
        }
    ]

    assert validate_clips(items, 100) == [
        {
            "start": 1.0,
            "end": 2.0,
            "content": "x",
            "first_word": "But",
            "last_word": "done",
        }
    ]


def test_validate_drops_empty_or_non_string_word_anchors():
    items = [
        {
            "start": 1,
            "end": 2,
            "content": "x",
            "first_word": 5,
            "last_word": "",
        }
    ]

    assert validate_clips(items, 100) == [
        {"start": 1.0, "end": 2.0, "content": "x"}
    ]


@pytest.mark.parametrize(
    "start,end,expected",
    [
        (0.0, 29.5, True),
        (0.0, 14.5, False),
        (0.0, 60.5, False),
    ],
)
def test_hard_filter_duration_window(start, end, expected):
    assert passes_hard_filters({"start": start, "end": end}, "Hello world") is expected


@pytest.mark.parametrize(
    "text",
    ["And then it happened", "But wait", "Which leads me", "So the lesson is"],
)
def test_hard_filter_rejects_weak_openers(text):
    assert passes_hard_filters({"start": 0.0, "end": 30.0}, text) is False


def test_hard_filter_rejects_empty_text():
    assert passes_hard_filters({"start": 0.0, "end": 30.0}, "   ") is False


def test_overlap_uses_share_of_the_shorter_clip():
    assert overlaps({"start": 0.0, "end": 30.0}, {"start": 10.0, "end": 40.0})
    assert not overlaps({"start": 0.0, "end": 30.0}, {"start": 28.0, "end": 58.0})


def test_choose_applies_min_score_and_non_overlap():
    candidates = [
        {"start": 0.0, "end": 30.0, "text": "first"},
        {"start": 10.0, "end": 40.0, "text": "overlap"},
        {"start": 100.0, "end": 130.0, "text": "far"},
    ]
    chosen = _choose(
        candidates,
        [{"id": 0, "score": 9}, {"id": 1, "score": 8}, {"id": 2, "score": 7}],
    )

    assert [clip["text"] for clip in chosen] == ["first", "far"]


def test_choose_drops_below_min_score_and_raises_when_no_scores():
    candidates = [{"start": 0.0, "end": 30.0, "text": "weak"}]

    assert _choose(candidates, [{"id": 0, "score": 6}]) == []

    with pytest.raises(UserError, match="no usable scores"):
        _choose(candidates, [])


def test_select_runs_candidates_then_ranking_and_writes_sorted_clips(tmp_path):
    calls = []

    def fake_call(kind, text):
        calls.append((kind, text))
        if kind == "candidates":
            return [
                {"start": 100.2, "end": 130.1, "first_word": "Another", "last_word": "idea"},
                {"start": 0.2, "end": 29.8, "first_word": "Hello", "last_word": "world"},
            ]
        return [{"id": 0, "score": 8}, {"id": 1, "score": 9}]

    output = select_clips(SEGMENTS, WORDS, fake_call, 200, tmp_path)

    assert [kind for kind, _ in calls] == ["candidates", "rank"]
    assert output == tmp_path / "clips.json"
    assert json.loads(output.read_text(encoding="utf-8")) == [
        {
            "start": 0.0,
            "end": 29.5,
            "content": "Hello world",
            "first_word": "Hello",
            "last_word": "world",
        },
        {
            "start": 100.0,
            "end": 130.5,
            "content": "Another idea",
            "first_word": "Another",
            "last_word": "idea",
        },
    ]


def test_select_filters_weak_candidates_before_ranking(tmp_path):
    calls = []

    def fake_call(kind, text):
        calls.append((kind, text))
        if kind == "candidates":
            return [{"start": 0.0, "end": 10.0}]
        return []

    output = select_clips(SEGMENTS, WORDS, fake_call, 200, tmp_path)

    assert [kind for kind, _ in calls] == ["candidates"]
    assert json.loads(output.read_text(encoding="utf-8")) == []


def test_select_reuses_cached_output_and_force_reruns(tmp_path, capsys):
    calls = []

    def fake_call(kind, text):
        calls.append(kind)
        if kind == "candidates":
            return [{"start": 0.2, "end": 29.8}]
        return [{"id": 0, "score": 9}]

    first = select_clips(SEGMENTS, WORDS, fake_call, 200, tmp_path)
    cached = select_clips(SEGMENTS, WORDS, fake_call, 200, tmp_path)

    assert cached == first
    assert calls == ["candidates", "rank"]
    assert "Reusing cached work: clip selection" in capsys.readouterr().out

    select_clips(SEGMENTS, WORDS, fake_call, 200, tmp_path, force=True)

    assert calls == ["candidates", "rank", "candidates", "rank"]


def test_select_empty_result_writes_empty_list_and_prints_notice(tmp_path, capsys):
    output = select_clips([], [], lambda kind, text: [], 10, tmp_path)

    assert json.loads(output.read_text(encoding="utf-8")) == []
    assert EMPTY_NOTICE in capsys.readouterr().out
