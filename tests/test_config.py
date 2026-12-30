"""Tests for config loading and validation."""

from pathlib import Path

import pytest

from clipper.config import load_config, load_env
from clipper.errors import UserError

CONFIG_PATH = Path(__file__).resolve().parents[1] / "caption_config.json"


def test_default_config_loads():
    config = load_config(CONFIG_PATH)
    assert config["words_per_group"] == 3
    assert config["seconds_per_group"] == 2.0
    assert config["grouping_mode"] == "words"
    assert config["position"] == "bottom"
    assert config["animation"] == "bounce"
    assert config["encoder"] == "libx264"
    assert config["chunk_minutes"] == 2
    assert config["whisper_model"] == "small"
    assert config["language"] == "en"


def test_overrides_are_applied():
    config = load_config(CONFIG_PATH, {"font_size": 48})
    assert config["font_size"] == 48


def test_unknown_key_raises():
    with pytest.raises(UserError, match="nope"):
        load_config(CONFIG_PATH, {"nope": 1})


def test_unknown_animation_raises():
    with pytest.raises(UserError, match="animation"):
        load_config(CONFIG_PATH, {"animation": "spin"})


def test_invalid_hex_raises():
    with pytest.raises(UserError, match="text_color"):
        load_config(CONFIG_PATH, {"text_color": "red"})


def test_words_per_group_below_one_raises():
    with pytest.raises(UserError, match="words_per_group"):
        load_config(CONFIG_PATH, {"words_per_group": 0})


def test_seconds_per_group_not_positive_raises():
    with pytest.raises(UserError, match="seconds_per_group"):
        load_config(CONFIG_PATH, {"seconds_per_group": 0})


def test_bad_position_raises():
    with pytest.raises(UserError, match="position"):
        load_config(CONFIG_PATH, {"position": "left"})


def test_bad_grouping_mode_raises():
    with pytest.raises(UserError, match="grouping_mode"):
        load_config(CONFIG_PATH, {"grouping_mode": "lines"})


def test_bad_encoder_raises():
    with pytest.raises(UserError, match="encoder"):
        load_config(CONFIG_PATH, {"encoder": "x265"})


@pytest.mark.parametrize(
    "key",
    [
        "bold",
        "highlight_active_word",
        "uppercase",
        "break_on_sentence_end",
        "animation_per_word",
    ],
)
def test_non_bool_raises(key):
    with pytest.raises(UserError, match=key):
        load_config(CONFIG_PATH, {key: "yes"})


def test_load_env_reads_langsmith_with_legacy_fallback(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_PROJECT", "goldclipper")

    env = load_env()

    assert env["LANGSMITH_TRACING"] == "true"
    assert env["LANGSMITH_PROJECT"] == "goldclipper"
