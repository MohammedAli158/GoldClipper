"""Caption grouping helpers.

``group_words`` turns the flat word list of one clip into caption groups.
Grouping is driven by ``cfg`` (``grouping_mode``, ``words_per_group``,
``seconds_per_group`` and ``break_on_sentence_end``) and never calls an LLM.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from .config import GROUPING_MODES
from .errors import UserError

SENTENCE_ENDINGS = (".", "?", "!")
TRAILING_CLOSERS = ('"', "'", "`", "”", "’", "»", ")", "]", "}", "）", "】")


@dataclass
class Group:
    """One caption group: its words plus the times the group is displayed."""

    words: list[dict] = field(default_factory=list)
    start: float = 0.0
    end: float = 0.0


def _is_time(value: object) -> bool:
    """True for a finite real number, but never for a bool."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _usable_words(words: Iterable[object]) -> list[dict]:
    """Keep only word mappings with a numeric, finite start and end."""
    usable: list[dict] = []
    for word in words or []:
        if not isinstance(word, Mapping):
            continue
        start = word.get("start")
        end = word.get("end")
        if not _is_time(start) or not _is_time(end):
            continue
        usable.append(
            {
                "word": str(word.get("word", "")),
                "start": float(start),
                "end": float(end),
            }
        )
    return usable


def _ends_sentence(text: str) -> bool:
    """True when the text ends with . ? or ! after stripping quotes/brackets."""
    stripped = text.rstrip()
    while stripped and stripped[-1] in TRAILING_CLOSERS:
        stripped = stripped[:-1].rstrip()
    return stripped.endswith(SENTENCE_ENDINGS)


def _words_per_group(cfg: Mapping) -> int:
    value = cfg.get("words_per_group", 3)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise UserError(
            f"Invalid config 'words_per_group': {value!r}. "
            "Allowed values: an integer >= 1."
        )
    return value


def _seconds_per_group(cfg: Mapping) -> float:
    value = cfg.get("seconds_per_group", 2.0)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise UserError(
            f"Invalid config 'seconds_per_group': {value!r}. "
            "Allowed values: a number > 0."
        )
    return float(value)


def group_words(words: Iterable[object], cfg: Mapping) -> list[Group]:
    """Group consecutive words into caption groups.

    In ``words`` mode a group holds ``words_per_group`` consecutive words. In
    ``seconds`` mode each group holds the words whose start falls in the same
    ``floor(start / seconds_per_group)`` window. When
    ``break_on_sentence_end`` is true a group also ends right after a word
    whose text ends with ``.``, ``?`` or ``!`` (trailing quotes and brackets are
    stripped first).

    A group's ``start`` is its first word's start. Its ``end`` is the next
    group's first word start, or the last word's end for the final group.
    """
    mode = cfg.get("grouping_mode", "words")
    if mode not in GROUPING_MODES:
        raise UserError(
            f"Invalid config 'grouping_mode': {mode!r}. "
            f"Allowed values: {', '.join(GROUPING_MODES)}."
        )

    usable = _usable_words(words)
    if not usable:
        return []

    per_words = _words_per_group(cfg) if mode == "words" else 1
    per_seconds = _seconds_per_group(cfg) if mode == "seconds" else 1.0
    break_on_sentence_end = bool(cfg.get("break_on_sentence_end", False))

    buckets: list[list[dict]] = []
    current: list[dict] = []
    current_window = 0

    def flush() -> None:
        nonlocal current
        if current:
            buckets.append(current)
            current = []

    for word in usable:
        if mode == "seconds":
            window = int(math.floor(word["start"] / per_seconds))
            if current and window != current_window:
                flush()
            if not current:
                current_window = window

        current.append(word)

        if mode == "words" and len(current) >= per_words:
            flush()
        elif break_on_sentence_end and _ends_sentence(word["word"]):
            flush()

    flush()

    groups: list[Group] = []
    for index, bucket in enumerate(buckets):
        start = bucket[0]["start"]
        if index + 1 < len(buckets):
            end = buckets[index + 1][0]["start"]
        else:
            end = bucket[-1]["end"]
        groups.append(Group(words=bucket, start=start, end=end))

    return groups
