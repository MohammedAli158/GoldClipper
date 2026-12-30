"""Tests for ASS animation override tags."""

import pytest

from clipper.ass import animation_tags, build_ass
from clipper.errors import UserError
from clipper.grouping import Group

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
    "animation": "fade",
    "animation_duration_ms": 300,
}


def _word(text, start, end):
    return {"word": text, "start": start, "end": end}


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


def _events(script):
    return [line for line in script.splitlines() if line.startswith("Dialogue:")]


def _text(line):
    return line.split(",", 9)[9]


def test_none_returns_empty():
    assert animation_tags("none", 300, CFG) == ""


def test_fade_returns_fad_tag():
    assert animation_tags("fade", 300, CFG) == "{\\fad(300,0)}"


def test_pop_overshoots_then_returns_to_full_size():
    tags = animation_tags("pop", 300, CFG)

    assert "\\t(0,150,\\fscx115\\fscy115)" in tags
    assert "\\t(150,300,\\fscx100\\fscy100)" in tags


def test_scale_grows_from_seventy_percent():
    tags = animation_tags("scale", 300, CFG)

    assert "\\fscx70\\fscy70" in tags
    assert "\\t(0,300,\\fscx100\\fscy100)" in tags


def test_slide_up_moves_from_below_the_final_position():
    tags = animation_tags("slide_up", 300, CFG)

    assert "\\move(540,1900,540,1840,0,300)" in tags


def test_bounce_uses_chained_transforms():
    tags = animation_tags("bounce", 300, CFG)

    assert "\\t(0,75," in tags
    assert "\\t(75,150," in tags
    assert "\\t(150,225," in tags
    assert "\\t(225,300,\\fscx100\\fscy100)" in tags


def test_duration_is_taken_from_the_argument():
    assert "\\fad(500,0)" in animation_tags("fade", 500, CFG)


def test_unknown_name_raises():
    with pytest.raises(UserError, match="animation"):
        animation_tags("spin", 300, CFG)


def test_animation_is_prepended_to_the_first_event_only():
    events = _events(build_ass([_three_word_group()], CFG, "Arimo"))

    assert "\\fad(300,0)" in _text(events[0])
    assert all("\\fad(" not in _text(line) for line in events[1:])


def test_animation_per_word_repeats_on_every_event():
    events = _events(
        build_ass(
            [_three_word_group()],
            {**CFG, "animation_per_word": True},
            "Arimo",
        )
    )

    assert len(events) == 3
    assert all("\\fad(300,0)" in _text(line) for line in events)


def test_animation_applies_to_the_single_event_without_highlight():
    script = build_ass(
        [_three_word_group()], {**CFG, "highlight_active_word": False}, "Arimo"
    )
    events = _events(script)

    assert len(events) == 1
    assert "\\fad(300,0)" in _text(events[0])


def test_missing_animation_means_no_override_block():
    cfg = {key: value for key, value in CFG.items() if key != "animation"}
    events = _events(build_ass([_three_word_group()], cfg, "Arimo"))

    assert all("\\fad(" not in _text(line) for line in events)
    assert all("\\t(" not in _text(line) for line in events)
