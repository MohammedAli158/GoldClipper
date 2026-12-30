"""Configuration loading and validation."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .errors import UserError

HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

ENV_FILENAME = ".env"

BOOL_KEYS = (
    "bold",
    "highlight_active_word",
    "uppercase",
    "break_on_sentence_end",
    "animation_per_word",
)
HEX_KEYS = ("text_color", "highlight_color", "outline_color", "shadow_color")
ANIMATIONS = ("none", "fade", "pop", "scale", "slide_up", "bounce")
POSITIONS = ("bottom", "center", "top")
GROUPING_MODES = ("words", "seconds")
ENCODERS = ("libx264", "nvenc")

KNOWN_KEYS = (
    "font_family",
    "font_size",
    "bold",
    "text_color",
    "highlight_color",
    "outline_color",
    "shadow_color",
    "outline_width",
    "shadow_depth",
    "highlight_active_word",
    "uppercase",
    "position",
    "vertical_margin",
    "animation",
    "animation_duration_ms",
    "animation_per_word",
    "grouping_mode",
    "words_per_group",
    "seconds_per_group",
    "break_on_sentence_end",
    "chunk_minutes",
    "whisper_model",
    "language",
    "initial_prompt",
    "compute_type",
    "batch_size",
    "crop_smoothing",
    "encoder",
)


def _allowed(values: tuple[str, ...]) -> str:
    return ", ".join(values)


def _fail(key: str, value: object, allowed: str) -> None:
    raise UserError(f"Invalid config '{key}': {value!r}. Allowed values: {allowed}.")


def validate_config(config: dict) -> None:
    """Raise UserError for the first invalid value found."""
    unknown = sorted(set(config) - set(KNOWN_KEYS))
    if unknown:
        raise UserError(
            f"Unknown config key(s): {', '.join(unknown)}. "
            f"Allowed keys: {', '.join(KNOWN_KEYS)}."
        )

    for key in BOOL_KEYS:
        if key in config and not isinstance(config[key], bool):
            _fail(key, config[key], "true, false")

    for key in HEX_KEYS:
        value = config.get(key)
        if key in config and not (isinstance(value, str) and HEX_RE.match(value)):
            _fail(key, value, "a hex colour like #RRGGBB")

    if "animation" in config and config["animation"] not in ANIMATIONS:
        _fail("animation", config["animation"], _allowed(ANIMATIONS))

    if "position" in config and config["position"] not in POSITIONS:
        _fail("position", config["position"], _allowed(POSITIONS))

    if "grouping_mode" in config and config["grouping_mode"] not in GROUPING_MODES:
        _fail("grouping_mode", config["grouping_mode"], _allowed(GROUPING_MODES))

    if "encoder" in config and config["encoder"] not in ENCODERS:
        _fail("encoder", config["encoder"], _allowed(ENCODERS))

    if "words_per_group" in config:
        value = config["words_per_group"]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            _fail("words_per_group", value, "an integer >= 1")

    if "seconds_per_group" in config:
        value = config["seconds_per_group"]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            _fail("seconds_per_group", value, "a number > 0")


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load the JSON config, apply overrides, validate and return it."""
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
    except FileNotFoundError:
        raise UserError(f"Config file not found: {config_path}") from None
    except json.JSONDecodeError as exc:
        raise UserError(f"Config file is not valid JSON: {config_path} ({exc})") from None

    if not isinstance(config, dict):
        raise UserError(f"Config file must contain a JSON object: {config_path}")

    if overrides:
        config.update(overrides)

    validate_config(config)
    return config


def _find_env_file() -> Path | None:
    """Return the .env file to read: the working directory, else the project root.

    The start scripts and Docker both run from the project root, so checking
    those two locations covers every supported way of launching the CLI.
    """
    candidates = [
        Path.cwd() / ENV_FILENAME,
        Path(__file__).resolve().parents[2] / ENV_FILENAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _read_env_file(path: Path | None) -> dict:
    """Parse a dotenv-style file into a dict; missing files yield an empty dict.

    Lines are ``KEY=value`` (an optional ``export`` prefix, surrounding quotes
    and blank or ``#``-comment lines are tolerated). Values are returned as
    plain strings, with empty values meaning "not set".
    """
    if path is None:
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}

    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        if not key:
            continue
        values[key] = value.strip().strip('"').strip("'")
    return values


def _get_setting(name: str, legacy: str, file_values: dict) -> str:
    """Read one setting: process environment first, then the .env file."""
    value = os.environ.get(name) or (legacy and os.environ.get(legacy, ""))
    if value:
        return value
    return file_values.get(name, "") or (legacy and file_values.get(legacy, "")) or ""


def load_env() -> dict:
    """Return the API and optional tracing settings.

    Values come from the process environment first (so Docker's ``env_file``
    and shell exports win) and from the ``.env`` file otherwise, which is what
    makes a plain local run pick up the same settings. Missing values come
    back as empty strings. LangSmith is never required: the LANGSMITH_* names
    win, and the legacy LANGCHAIN_* names still work.
    """
    file_values = _read_env_file(_find_env_file())
    return {
        "OPENAI_API_KEY": _get_setting("OPENAI_API_KEY", "", file_values),
        "OPENAI_MODEL": _get_setting("OPENAI_MODEL", "", file_values),
        "OPENAI_BASE_URL": _get_setting("OPENAI_BASE_URL", "", file_values),
        "LANGSMITH_TRACING": _get_setting(
            "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", file_values
        ),
        "LANGSMITH_API_KEY": _get_setting(
            "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY", file_values
        ),
        "LANGSMITH_PROJECT": _get_setting(
            "LANGSMITH_PROJECT", "LANGCHAIN_PROJECT", file_values
        ),
        "LANGSMITH_ENDPOINT": _get_setting(
            "LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT", file_values
        ),
    }


def require_api_settings() -> dict:
    """Return the API settings or raise UserError if key or model is missing."""
    settings = load_env()
    if not settings["OPENAI_API_KEY"]:
        raise UserError("OPENAI_API_KEY is not set. Add it to your environment or .env file.")
    if not settings["OPENAI_MODEL"]:
        raise UserError("OPENAI_MODEL is not set. Add it to your environment or .env file.")
    return settings
