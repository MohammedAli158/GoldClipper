"""Tests for clip-relative timestamp shifting."""

import json

import pytest

from clipper.shifting import (
    CLIPS_DIRNAME,
    CLIP_WORDS_TEMPLATE,
    TIME_EPSILON,
    shift_words,
    write_clip_words,
)


def _word(text, start, end):
    return {"word": text, "start": start, "end": end}


WORDS = [
    _word("before", 0.0, 1.0),
    _word("one", 2.0, 2.5),
    _word("two", 2.6, 3.0),
    _word("three", 3.1, 4.0),
    _word("after", 5.0, 6.0),
]


def test_words_fully_inside_are_kept():
    shifted = shift_words(WORDS, 2.0, 4.0)

    assert [word["word"] for word in shifted] == ["one", "two", "three"]


def test_word_straddling_start_is_excluded():
    words = [_word("straddle", 1.8, 2.2), _word("ok", 2.2, 3.0)]

    assert [word["word"] for word in shift_words(words, 2.0, 3.0)] == ["ok"]


def test_word_straddling_end_is_excluded():
    words = [_word("ok", 2.0, 3.0), _word("straddle", 2.9, 3.2)]

    assert [word["word"] for word in shift_words(words, 2.0, 3.0)] == ["ok"]


def test_shifted_times_are_exact():
    shifted = shift_words([_word("one", 10.5, 11.25)], 10.0, 12.0)

    assert shifted == [{"word": "one", "start": 0.5, "end": 1.25}]


def test_first_word_of_clip_starts_at_zero():
    shifted = shift_words(WORDS, 2.0, 4.0)

    assert shifted[0]["start"] == 0.0
    assert all(word["start"] >= 0 for word in shifted)


def test_words_at_exact_clip_boundaries_are_kept():
    shifted = shift_words([_word("edge", 2.0, 4.0)], 2.0, 4.0)

    assert shifted == [{"word": "edge", "start": 0.0, "end": 2.0}]


def test_float_noise_within_epsilon_is_tolerated():
    clip_start = 0.1
    clip_end = 0.3

    shifted = shift_words([_word("noise", clip_start, clip_end)], clip_start, clip_end)

    assert shifted[0]["start"] >= -TIME_EPSILON
    assert shifted[0]["end"] <= (clip_end - clip_start) + TIME_EPSILON


def test_injected_bad_word_triggers_the_assertion():
    bad = _word("bad", 2.5, 1.5)

    with pytest.raises(AssertionError, match="negative time"):
        shift_words([bad], 2.0, 4.0)


def test_invalid_words_are_ignored():
    words = [None, "nope", _word("bad", None, 2.0), _word("ok", 2.0, 3.0)]

    assert [word["word"] for word in shift_words(words, 2.0, 3.0)] == ["ok"]


def test_wrapper_writes_zero_padded_files(tmp_path):
    clips = [
        {"start": 2.0, "end": 4.0, "content": "first"},
        {"start": 2.0, "end": 3.0, "content": "second"},
    ]

    written = write_clip_words(clips, WORDS, tmp_path)

    assert written == [
        tmp_path / CLIPS_DIRNAME / "clip_001_words.json",
        tmp_path / CLIPS_DIRNAME / "clip_002_words.json",
    ]
    assert CLIP_WORDS_TEMPLATE.format(index=7) == "clip_007_words.json"

    first = json.loads(written[0].read_text(encoding="utf-8"))
    assert [word["word"] for word in first] == ["one", "two", "three"]
    assert [word["start"] for word in first] == pytest.approx([0.0, 0.6, 1.1])
    assert [word["end"] for word in first] == pytest.approx([0.5, 1.0, 2.0])

    second = json.loads(written[1].read_text(encoding="utf-8"))
    assert second == [
        {"word": "one", "start": 0.0, "end": 0.5},
        {"word": "two", "start": 0.6000000000000001, "end": 1.0},
    ]


def test_wrapper_reuses_cache_and_force_rewrites(tmp_path):
    clips = [{"start": 2.0, "end": 4.0, "content": "first"}]
    written = write_clip_words(clips, WORDS, tmp_path)
    original = written[0].read_text(encoding="utf-8")

    cached = write_clip_words(clips, [_word("changed", 2.0, 3.0)], tmp_path)

    assert cached == written
    assert written[0].read_text(encoding="utf-8") == original

    write_clip_words(clips, [_word("changed", 2.0, 3.0)], tmp_path, force=True)

    rewritten = json.loads(written[0].read_text(encoding="utf-8"))
    assert rewritten == [{"word": "changed", "start": 0.0, "end": 1.0}]


def test_wrapper_skips_invalid_clips_and_keeps_indices(tmp_path):
    clips = [
        {"start": 2.0, "end": 4.0, "content": "first"},
        {"start": "bad", "end": 4.0},
        {"start": 2.0, "end": 3.0, "content": "third"},
    ]

    written = write_clip_words(clips, WORDS, tmp_path)

    assert written == [
        tmp_path / CLIPS_DIRNAME / "clip_001_words.json",
        tmp_path / CLIPS_DIRNAME / "clip_003_words.json",
    ]


def test_wrapper_returns_empty_list_for_no_clips(tmp_path):
    assert write_clip_words([], WORDS, tmp_path) == []
