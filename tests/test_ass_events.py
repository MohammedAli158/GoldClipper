"""Tests for ASS dialogue events and active-word highlighting."""

import pytest

from clipper.ass import build_ass
from clipper.grouping import Group

TEXT = "&HFFFFFF&"
HIGHLIGHT = "&H00D7FF&"

CFG = {
    "font_family": "Arimo",
    "font_size": 64,
    "bold": True,
    "text_color": "#FFFFFF",
    "highlight_color": "#FFD700",
    "outline_color": "#000000",
    "shadow_color": "#000000",
    "outline_width": 4,
    "shadow_depth": 2,
    "position": "bottom",
    "vertical_margin": 80,
    "highlight_active_word": True,
    "uppercase": False,
}


def _word(text, start, end):
    return {"word": text, "start": start, "end": end}


def _events(script):
    return [line for line in script.splitlines() if line.startswith("Dialogue:")]


def _fields(line):
    return line.split(",", 9)


def _text(line):
    return _fields(line)[9]


def _centiseconds(stamp):
    hours, minutes, rest = stamp.split(":")
    seconds, hundredths = rest.split(".")
    return (
        int(hours) * 360000
        + int(minutes) * 6000
        + int(seconds) * 100
        + int(hundredths)
    )


def _three_word_group():
    return Group(
        words=[
            _word("one", 0.0, 0.4),
            _word("two", 0.4, 0.8),
            _word("three", 0.8, 1.2),
        ],
        start=0.0,
        end=1.2,
    )


def test_three_word_group_yields_three_events():
    script = build_ass([_three_word_group()], CFG, "Arimo")

    assert len(_events(script)) == 3


def test_each_event_contains_all_words():
    events = _events(build_ass([_three_word_group()], CFG, "Arimo"))

    for line in events:
        text = _text(line)
        assert "one" in text
        assert "two" in text
        assert "three" in text


def test_only_one_word_is_highlighted_per_event():
    events = _events(build_ass([_three_word_group()], CFG, "Arimo"))

    for line in events:
        assert _text(line).count(HIGHLIGHT) == 1


def test_highlight_moves_from_word_to_word():
    events = _events(build_ass([_three_word_group()], CFG, "Arimo"))
    highlighted = []

    for line in events:
        text = _text(line)
        marker = text.index(HIGHLIGHT)
        for word in ("one", "two", "three"):
            if text.index(word) > marker:
                highlighted.append(word)
                break

    assert highlighted == ["one", "two", "three"]


def test_windows_are_contiguous_and_cover_the_group():
    group = _three_word_group()
    events = _events(build_ass([group], CFG, "Arimo"))
    windows = [
        (_centiseconds(_fields(line)[1]), _centiseconds(_fields(line)[2]))
        for line in events
    ]

    assert windows == [(0, 40), (40, 80), (80, 120)]
    assert windows[0][0] == round(group.start * 100)
    assert windows[-1][1] == round(group.end * 100)


def test_final_window_extends_to_the_clip_duration():
    events = _events(build_ass([_three_word_group()], CFG, "Arimo", duration=2.0))
    windows = [
        (_centiseconds(_fields(line)[1]), _centiseconds(_fields(line)[2]))
        for line in events
    ]

    assert windows == [(0, 40), (40, 80), (80, 200)]


def test_only_the_last_group_is_extended_to_the_duration():
    groups = [
        Group(words=[_word("one", 0.0, 0.4)], start=0.0, end=0.4),
        Group(words=[_word("two", 1.0, 1.4)], start=1.0, end=1.4),
    ]
    events = _events(build_ass(groups, CFG, "Arimo", duration=3.0))
    windows = [
        (_centiseconds(_fields(line)[1]), _centiseconds(_fields(line)[2]))
        for line in events
    ]

    assert windows == [(0, 40), (100, 300)]


def test_an_empty_last_group_does_not_block_the_extension():
    groups = [
        Group(words=[_word("one", 0.0, 0.4)], start=0.0, end=0.4),
        Group(words=[], start=0.4, end=2.0),
    ]
    events = _events(build_ass(groups, CFG, "Arimo", duration=2.0))

    assert _fields(events[-1])[2] == "0:00:02.00"


def test_a_shorter_duration_does_not_clip_the_last_window():
    events = _events(build_ass([_three_word_group()], CFG, "Arimo", duration=1.0))
    windows = [
        (_centiseconds(_fields(line)[1]), _centiseconds(_fields(line)[2]))
        for line in events
    ]

    assert windows[-1] == (80, 120)


def test_highlight_false_makes_one_event_per_group():
    groups = [
        Group(words=[_word("hello", 0.0, 0.4), _word("there", 0.4, 0.8)], start=0.0, end=0.8),
        Group(words=[_word("again", 1.0, 1.5)], start=1.0, end=1.5),
    ]
    script = build_ass(groups, {**CFG, "highlight_active_word": False}, "Arimo")

    events = _events(script)
    assert len(events) == 2
    assert _text(events[0]) == "hello there"
    assert _text(events[1]) == "again"
    assert all(HIGHLIGHT not in _text(line) for line in events)


def test_time_format_is_h_mm_ss_centiseconds():
    group = Group(
        words=[
            _word("a", 0.0, 0.1),
            _word("b", 1.234, 1.3),
            _word("c", 61.5, 61.6),
        ],
        start=0.0,
        end=3661.99,
    )
    events = _events(build_ass([group], CFG, "Arimo"))

    assert [_fields(line)[1] for line in events] == [
        "0:00:00.00",
        "0:00:01.23",
        "0:01:01.50",
    ]
    assert _fields(events[-1])[2] == "1:01:01.99"


def test_uppercase_applies_to_all_words():
    script = build_ass([_three_word_group()], {**CFG, "uppercase": True}, "Arimo")

    for line in _events(script):
        text = _text(line)
        assert "ONE" in text
        assert "TWO" in text
        assert "THREE" in text


def test_special_characters_are_escaped():
    group = Group(
        words=[
            _word("{braces}", 0.0, 0.5),
            _word("back\\slash", 0.5, 1.0),
            _word("line\nbreak", 1.0, 1.5),
        ],
        start=0.0,
        end=1.5,
    )
    script = build_ass([group], {**CFG, "highlight_active_word": False}, "Arimo")

    text = _text(_events(script)[0])
    assert "\\{braces\\}" in text
    assert "back\\\\slash" in text
    assert "line\\Nbreak" in text


def test_text_colour_is_reset_after_the_active_word():
    events = _events(build_ass([_three_word_group()], CFG, "Arimo"))

    for line, word in zip(events, ("one", "two", "three")):
        text = _text(line)
        assert f"{{\\1c{HIGHLIGHT}}}{word}{{\\1c{TEXT}}}" in text


def test_build_ass_starts_with_the_header():
    script = build_ass([_three_word_group()], CFG, "Arimo")

    assert script.startswith("[Script Info]")
    assert "[Events]" in script


def test_empty_groups_only_produce_the_header():
    script = build_ass([], CFG, "Arimo")

    assert _events(script) == []
    assert script.startswith("[Script Info]")


def test_groups_without_words_are_skipped():
    script = build_ass([Group(words=[], start=0.0, end=1.0)], CFG, "Arimo")

    assert _events(script) == []
