"""ASS subtitle generation helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

from .config import ANIMATIONS
from .errors import UserError

HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
ALIGNMENTS = {"bottom": 2, "center": 5, "top": 8}
PLAY_RES_X = 1080
PLAY_RES_Y = 1920
DEFAULT_ANIMATION_MS = 300
POP_OVERSHOOT = 115
SCALE_START = 70
SLIDE_OFFSET = 60

STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
    "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
    "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
    "MarginL, MarginR, MarginV, Encoding"
)
EVENT_FORMAT = (
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
    "Effect, Text"
)


def hex_to_ass(value: str) -> str:
    """Convert ``#RRGGBB`` to ASS ``&HBBGGRR&`` (byte order reversed)."""
    if not isinstance(value, str) or not HEX_RE.match(value):
        raise UserError(f"Invalid ASS colour: {value!r}. Expected #RRGGBB.")
    red, green, blue = value[1:3], value[3:5], value[5:7]
    return f"&H{blue}{green}{red}&".upper()


def _number(value: object) -> str:
    """Format a numeric config value without a needless decimal part."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _format_time(seconds: object) -> str:
    """Format seconds as ASS ``H:MM:SS.cc`` (centiseconds, rounded half up)."""
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        raise UserError(f"Invalid ASS time: {seconds!r}.") from None
    if value < 0 or value != value or value == float("inf"):
        raise UserError(f"Invalid ASS time: {seconds!r}.")

    centiseconds = int(value * 100 + 0.5)
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole_seconds, hundredths = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{hundredths:02d}"


def _escape_text(text: object) -> str:
    """Escape characters that ASS treats specially in dialogue text."""
    value = str(text)
    value = value.replace("\\", "\\\\")
    value = value.replace("{", "\\{").replace("}", "\\}")
    value = value.replace("\r\n", "\\N").replace("\r", "\\N").replace("\n", "\\N")
    return value


def _group_value(group: object, name: str) -> object:
    """Read a group field from an object or a mapping."""
    if isinstance(group, Mapping):
        return group.get(name)
    return getattr(group, name, None)


def _group_words(group: object) -> list[dict]:
    words = _group_value(group, "words")
    if not isinstance(words, (list, tuple)):
        return []
    usable: list[dict] = []
    for word in words:
        if not isinstance(word, Mapping):
            continue
        start = word.get("start")
        end = word.get("end")
        if isinstance(start, bool) or isinstance(end, bool):
            continue
        try:
            start = float(start)
            end = float(end)
        except (TypeError, ValueError):
            continue
        if start != start or end != end or start == float("inf") or end == float("inf"):
            continue
        usable.append({"word": str(word.get("word", "")), "start": start, "end": end})
    return usable


def _event_text(words: list[dict], cfg: Mapping, active: int | None) -> str:
    """Render one group's text, optionally highlighting one active word."""
    uppercase = bool(cfg.get("uppercase", False))
    text_color = hex_to_ass(cfg.get("text_color", "#FFFFFF"))
    highlight_color = hex_to_ass(cfg.get("highlight_color", "#FFD700"))

    parts: list[str] = []
    for index, word in enumerate(words):
        text = _escape_text(word["word"].upper() if uppercase else word["word"])
        if active is None:
            parts.append(text)
        elif index == active:
            parts.append(
                f"{{\\1c{highlight_color}}}{text}{{\\1c{text_color}}}"
            )
        else:
            parts.append(f"{{\\1c{text_color}}}{text}")
    return " ".join(parts)


def _animation_duration(duration_ms: object) -> int:
    """Return a non-negative whole-millisecond animation duration."""
    if isinstance(duration_ms, bool):
        raise UserError(f"Invalid animation duration: {duration_ms!r}.")
    try:
        value = float(duration_ms)
    except (TypeError, ValueError):
        raise UserError(f"Invalid animation duration: {duration_ms!r}.") from None
    if not math.isfinite(value) or value < 0:
        raise UserError(f"Invalid animation duration: {duration_ms!r}.")
    return int(round(value))


def _animation_anchor_y(cfg: Mapping) -> int:
    """Return the vertical anchor (in script pixels) for the configured position."""
    position = cfg.get("position", "bottom")
    margin = cfg.get("vertical_margin", 80)
    try:
        margin = int(margin)
    except (TypeError, ValueError):
        margin = 80
    if position == "top":
        return margin
    if position == "center":
        return PLAY_RES_Y // 2
    return PLAY_RES_Y - margin


def animation_tags(name: object, duration_ms: object, cfg: Mapping) -> str:
    """Return the ASS override block for one animation, or ``""`` for none.

    The returned block is meant to be prepended to a group's first Dialogue
    event only, so later per-word events of the same group do not re-trigger
    the animation.
    """
    if name == "none":
        return ""
    if name not in ANIMATIONS:
        raise UserError(
            f"Invalid animation: {name!r}. Allowed values: {', '.join(ANIMATIONS)}."
        )

    duration = _animation_duration(duration_ms)

    if name == "fade":
        tags = f"\\fad({duration},0)"
    elif name == "pop":
        half = duration // 2
        tags = (
            f"\\t(0,{half},\\fscx{POP_OVERSHOOT}\\fscy{POP_OVERSHOOT})"
            f"\\t({half},{duration},\\fscx100\\fscy100)"
        )
    elif name == "scale":
        tags = (
            f"\\fscx{SCALE_START}\\fscy{SCALE_START}"
            f"\\t(0,{duration},\\fscx100\\fscy100)"
        )
    elif name == "slide_up":
        final_y = _animation_anchor_y(cfg)
        tags = (
            f"\\move({PLAY_RES_X // 2},{final_y + SLIDE_OFFSET},"
            f"{PLAY_RES_X // 2},{final_y},0,{duration})"
        )
    else:  # bounce
        quarter = duration // 4
        tags = (
            f"\\t(0,{quarter},\\fscx{POP_OVERSHOOT}\\fscy{POP_OVERSHOOT})"
            f"\\t({quarter},{quarter * 2},\\fscx90\\fscy90)"
            f"\\t({quarter * 2},{quarter * 3},\\fscx105\\fscy105)"
            f"\\t({quarter * 3},{duration},\\fscx100\\fscy100)"
        )

    return "{" + tags + "}"


def _dialogue(start: object, end: object, text: str) -> str:
    return (
        f"Dialogue: 0,{_format_time(start)},{_format_time(end)},"
        f"Default,,0,0,0,,{text}"
    )


def _clip_duration(duration: object) -> float | None:
    """Return a usable clip duration, or None when it was not supplied."""
    if duration is None or isinstance(duration, bool):
        return None
    try:
        value = float(duration)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _extended_end(end: object, clip_duration: float | None) -> object:
    """Extend the final group's end to the clip end when one is known."""
    if clip_duration is None:
        return end
    try:
        end_value = float(end)
    except (TypeError, ValueError):
        return end
    return clip_duration if clip_duration > end_value else end


def build_ass(
    groups: object,
    cfg: Mapping,
    font_family: str,
    duration: float | None = None,
) -> str:
    """Build a complete ASS script from caption groups.

    With ``highlight_active_word`` false there is one Dialogue per group. With
    it true every word gets its own Dialogue showing the whole group text, with
    only that word in the highlight colour. Each word's window runs from its
    start to the next word's start, or to the group end for the last word.

    ``duration`` is the clip length in seconds. When given, the final group's
    last window is held until the end of the clip instead of the last word's
    end. ``animation_per_word`` re-applies the entrance animation to every
    word event (naive mode); by default it runs on the group's first event only.
    """
    lines = [build_header(cfg, font_family).rstrip("\n")]
    prepared = [
        (group, words)
        for group in list(groups or [])
        if (words := _group_words(group))
    ]
    clip_duration = _clip_duration(duration)
    animation_per_word = bool(cfg.get("animation_per_word", False))

    for group_index, (group, words) in enumerate(prepared):
        start = _group_value(group, "start")
        end = _group_value(group, "end")
        if group_index == len(prepared) - 1:
            end = _extended_end(end, clip_duration)
        animation = animation_tags(
            cfg.get("animation", "none"),
            cfg.get("animation_duration_ms", DEFAULT_ANIMATION_MS),
            cfg,
        )

        if not cfg.get("highlight_active_word", False):
            lines.append(
                _dialogue(start, end, animation + _event_text(words, cfg, None))
            )
            continue

        for index, word in enumerate(words):
            word_start = word["start"]
            word_end = words[index + 1]["start"] if index + 1 < len(words) else end
            prefix = animation if index == 0 or animation_per_word else ""
            lines.append(
                _dialogue(
                    word_start, word_end, prefix + _event_text(words, cfg, index)
                )
            )

    return "\n".join(lines) + "\n"


def build_header(cfg: Mapping, font_family: str) -> str:
    """Build the ASS script header, style line and events format line."""
    position = cfg.get("position", "bottom")
    if position not in ALIGNMENTS:
        raise UserError(
            f"Invalid config 'position': {position!r}. "
            f"Allowed values: {', '.join(ALIGNMENTS)}."
        )

    bold = -1 if cfg.get("bold", True) else 0
    style = ",".join(
        (
            "Style: Default",
            str(font_family),
            _number(cfg.get("font_size", 64)),
            hex_to_ass(cfg.get("text_color", "#FFFFFF")),
            hex_to_ass(cfg.get("highlight_color", "#FFD700")),
            hex_to_ass(cfg.get("outline_color", "#000000")),
            hex_to_ass(cfg.get("shadow_color", "#000000")),
            str(bold),
            "0",
            "0",
            "0",
            "100",
            "100",
            "0",
            "0",
            "1",
            _number(cfg.get("outline_width", 4)),
            _number(cfg.get("shadow_depth", 2)),
            str(ALIGNMENTS[position]),
            "10",
            "10",
            _number(cfg.get("vertical_margin", 80)),
            "1",
        )
    )

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        STYLE_FORMAT,
        style,
        "",
        "[Events]",
        EVENT_FORMAT,
    ]
    return "\n".join(lines) + "\n"
