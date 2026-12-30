"""Tests for font discovery and validation."""

from pathlib import Path

import pytest

from clipper.errors import UserError
from clipper.fonts_util import FONTS_DIR, build_font_map, list_fonts, validate_font


def test_build_font_map_reads_real_fonts():
    font_map = build_font_map(FONTS_DIR)
    expected = {
        "Arimo",
        "Atkinson Hyperlegible",
        "Bangers",
        "Barlow Condensed",
        "Figtree",
        "Jost",
        "Montserrat",
        "Open Sans",
        "Roboto",
    }
    assert expected <= set(font_map)
    assert all(path.is_file() for path in font_map.values())


def test_regular_face_is_preferred():
    font_map = build_font_map(FONTS_DIR)
    assert font_map["Arimo"].name == "Arimo-Regular.ttf"
    assert font_map["Montserrat"].name == "Montserrat-Regular.ttf"


def test_list_fonts_is_sorted():
    families = list_fonts()
    assert families == sorted(families)
    assert "Arimo" in families


def test_validate_font_accepts_known_family():
    font_map = build_font_map(FONTS_DIR)
    validate_font({"font_family": "Montserrat"}, font_map)


def test_unknown_font_error_lists_valid_families():
    font_map = {
        "Arimo": Path("Arimo-Regular.ttf"),
        "Montserrat": Path("Montserrat-Regular.ttf"),
    }
    with pytest.raises(UserError) as excinfo:
        validate_font({"font_family": "Arial"}, font_map)

    message = str(excinfo.value)
    assert "Arial" in message
    assert "Arimo" in message
    assert "Montserrat" in message


def test_missing_fonts_folder_raises(tmp_path):
    with pytest.raises(UserError, match="not found"):
        build_font_map(tmp_path / "missing")
