"""Tests for ASS colour conversion and the script header."""

import pytest

from clipper.ass import build_header, hex_to_ass
from clipper.errors import UserError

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
}


def test_hex_to_ass_reverses_byte_order():
    assert hex_to_ass("#FF0000") == "&H0000FF&"
    assert hex_to_ass("#00FF00") == "&H00FF00&"
    assert hex_to_ass("#112233") == "&H332211&"


def test_hex_to_ass_accepts_lowercase_and_uppercases_output():
    assert hex_to_ass("#aabbcc") == "&HCCBBAA&"


def test_hex_to_ass_rejects_invalid_values():
    with pytest.raises(UserError, match="ASS colour"):
        hex_to_ass("FF0000")


def test_header_declares_resolution_and_events_format():
    header = build_header(CFG, "Arimo")

    assert "[Script Info]" in header
    assert "PlayResX: 1080" in header
    assert "PlayResY: 1920" in header
    assert "[V4+ Styles]" in header
    assert "[Events]" in header
    assert "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text" in header


def test_style_line_uses_config_values():
    header = build_header(CFG, "Arimo")

    style_line = next(line for line in header.splitlines() if line.startswith("Style:"))

    assert "Default" in style_line
    assert ",Arimo," in style_line
    assert ",64," in style_line
    assert "&HFFFFFF&" in style_line
    assert "&H00D7FF&" in style_line
    assert ",4,2," in style_line
    assert style_line.endswith(",10,10,80,1")


def test_bold_true_is_minus_one_and_false_is_zero():
    assert ",Arimo,64,&HFFFFFF&,&H00D7FF&,&H000000&,&H000000&,-1," in build_header(
        CFG, "Arimo"
    )
    assert ",Arimo,64,&HFFFFFF&,&H00D7FF&,&H000000&,&H000000&,0," in build_header(
        {**CFG, "bold": False}, "Arimo"
    )


@pytest.mark.parametrize("position,alignment", [("bottom", 2), ("center", 5), ("top", 8)])
def test_alignment_follows_position(position, alignment):
    header = build_header({**CFG, "position": position}, "Arimo")
    style_line = next(line for line in header.splitlines() if line.startswith("Style:"))

    assert f",{alignment},10,10," in style_line


def test_invalid_position_raises():
    with pytest.raises(UserError, match="position"):
        build_header({**CFG, "position": "middle"}, "Arimo")
