"""Run summary file helpers.

``write_summary`` writes ``<output_dir>/clips.csv`` with one row per clip. The
``text`` column is rebuilt from the Whisper word timings instead of the LLM
``content``. The file is UTF-8 with a BOM so Excel detects the encoding.
"""

from __future__ import annotations

import csv
import math
import numbers
from collections.abc import Iterable, Mapping
from pathlib import Path

from .errors import UserError

SUMMARY_FILENAME = "clips.csv"
COLUMNS = ("number", "start_sec", "end_sec", "text")


def _is_time(value: object) -> bool:
    """True for a finite real number, but never for a bool."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _format_seconds(value: float) -> str:
    """Format a time for the CSV without needless trailing zeros."""
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _clip_text(words: Iterable[object], start: float, end: float) -> str:
    """Rebuild the spoken text from the words fully inside the clip range."""
    parts: list[str] = []
    for word in words or []:
        if not isinstance(word, Mapping):
            continue

        word_start = word.get("start")
        word_end = word.get("end")
        if not _is_time(word_start) or not _is_time(word_end):
            continue
        if float(word_start) < start or float(word_end) > end:
            continue

        text = str(word.get("word", "")).strip()
        if text:
            parts.append(text)

    return " ".join(parts)


def build_rows(clips: Iterable[object], words: Iterable[object]) -> list[list[str]]:
    """Return the CSV rows (header included) for the given clips and words."""
    word_list = list(words or [])
    rows: list[list[str]] = [list(COLUMNS)]

    for number, clip in enumerate(clips or [], start=1):
        if not isinstance(clip, Mapping):
            continue

        start = clip.get("start")
        end = clip.get("end")
        if not _is_time(start) or not _is_time(end):
            continue

        start_value = float(start)
        end_value = float(end)
        rows.append(
            [
                str(number),
                _format_seconds(start_value),
                _format_seconds(end_value),
                _clip_text(word_list, start_value, end_value),
            ]
        )

    return rows


def write_summary(
    output_dir: str | Path,
    clips: Iterable[object],
    words: Iterable[object],
) -> Path:
    """Write ``<output_dir>/clips.csv`` and return its path.

    Times are written trimmed to at most three decimals. The text comes from
    the Whisper words fully inside each clip's range; the clip ``content`` is
    ignored.
    """
    output_path = Path(output_dir) / SUMMARY_FILENAME
    rows = build_rows(clips, words)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".csv.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerows(rows)
        temporary_path.replace(output_path)
    except OSError as exc:
        temporary_path.unlink(missing_ok=True)
        raise UserError(f"Could not write summary: {exc}") from None

    return output_path
