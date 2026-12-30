"""Tests for caption grouping."""

import pytest

from clipper.errors import UserError
from clipper.grouping import Group, group_words


def _word(text, start, end):
    return {"word": text, "start": start, "end": end}


WORDS = [
    _word("one", 0.0, 0.5),
    _word("two", 0.5, 1.0),
    _word("three", 1.0, 1.5),
    _word("four", 1.5, 2.0),
    _word("five", 2.0, 2.5),
]

WORDS_CFG = {"grouping_mode": "words", "words_per_group": 2}


def test_words_mode_makes_consecutive_groups_of_fixed_size():
    groups = group_words(WORDS, WORDS_CFG)

    assert [len(group.words) for group in groups] == [2, 2, 1]
    assert [[word["word"] for word in group.words] for group in groups] == [
        ["one", "two"],
        ["three", "four"],
        ["five"],
    ]


def test_seconds_mode_makes_one_group_per_window():
    words = [
        _word("a", 0.0, 0.4),
        _word("b", 0.5, 0.9),
        _word("c", 1.9, 2.0),
        _word("d", 2.0, 2.4),
        _word("e", 3.5, 4.0),
    ]
    groups = group_words(words, {"grouping_mode": "seconds", "seconds_per_group": 2.0})

    assert [len(group.words) for group in groups] == [3, 2]


def test_sentence_break_splits_a_group_of_words():
    words = [
        _word("Hello.", 0.0, 0.5),
        _word("world", 0.5, 1.0),
        _word("How", 1.0, 1.5),
        _word("are", 1.5, 2.0),
        _word("you?", 2.0, 2.5),
    ]
    cfg = {**WORDS_CFG, "words_per_group": 10, "break_on_sentence_end": True}

    groups = group_words(words, cfg)

    assert [[word["word"] for word in group.words] for group in groups] == [
        ["Hello."],
        ["world", "How", "are", "you?"],
    ]


def test_sentence_break_can_be_disabled():
    words = [
        _word("Hello.", 0.0, 0.5),
        _word("world", 0.5, 1.0),
        _word("again!", 1.0, 1.5),
    ]
    cfg = {**WORDS_CFG, "words_per_group": 10, "break_on_sentence_end": False}

    groups = group_words(words, cfg)

    assert [len(group.words) for group in groups] == [3]


def test_sentence_break_ignores_trailing_quotes_and_brackets():
    words = [
        _word('Stop."', 0.0, 0.5),
        _word("(Really?)", 0.5, 1.0),
        _word("done", 1.0, 1.5),
    ]
    cfg = {**WORDS_CFG, "words_per_group": 10, "break_on_sentence_end": True}

    groups = group_words(words, cfg)

    assert [len(group.words) for group in groups] == [1, 1, 1]


def test_sentence_break_applies_in_seconds_mode():
    words = [
        _word("a", 0.0, 0.4),
        _word("b.", 0.5, 0.9),
        _word("c", 1.0, 1.4),
        _word("d", 2.0, 2.4),
    ]
    cfg = {
        "grouping_mode": "seconds",
        "seconds_per_group": 2.0,
        "break_on_sentence_end": True,
    }

    groups = group_words(words, cfg)

    assert [len(group.words) for group in groups] == [2, 1, 1]


def test_display_times_use_next_group_start_and_last_word_end():
    groups = group_words(WORDS, WORDS_CFG)

    assert [group.start for group in groups] == pytest.approx([0.0, 1.0, 2.0])
    assert [group.end for group in groups] == pytest.approx([1.0, 2.0, 2.5])


def test_group_exposes_words_start_and_end():
    group = group_words([_word("solo", 3.0, 3.5)], WORDS_CFG)[0]

    assert isinstance(group, Group)
    assert group.words == [{"word": "solo", "start": 3.0, "end": 3.5}]
    assert group.start == 3.0
    assert group.end == 3.5


def test_empty_input_returns_no_groups():
    assert group_words([], WORDS_CFG) == []


def test_words_without_usable_times_are_ignored():
    words = [None, "nope", _word("bad", None, 1.0), _word("ok", 0.0, 0.5)]

    groups = group_words(words, WORDS_CFG)

    assert [[word["word"] for word in group.words] for group in groups] == [["ok"]]


def test_unknown_grouping_mode_raises():
    with pytest.raises(UserError, match="grouping_mode"):
        group_words(WORDS, {"grouping_mode": "sentences"})


def test_invalid_words_per_group_raises():
    with pytest.raises(UserError, match="words_per_group"):
        group_words(WORDS, {"grouping_mode": "words", "words_per_group": 0})


def test_invalid_seconds_per_group_raises():
    with pytest.raises(UserError, match="seconds_per_group"):
        group_words(WORDS, {"grouping_mode": "seconds", "seconds_per_group": 0})
