"""Word-boundary snapping helpers.

``snap_clips`` is pure and snaps clip start/end times onto Whisper word
boundaries. When a clip carries an LLM-quoted ``first_word``/``last_word`` the
boundary is anchored to that phrase so a correct pick is not dragged off the
hook. ``snap_clips_file`` writes the result to ``<workdir>/clips_snapped.json``
and is called by the pipeline.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from .errors import UserError
from .videos import log_cached, stage_done

CLIPS_SNAPPED_FILENAME = "clips_snapped.json"
SNAPPED_STAGE_NAME = "word-boundary snapping"
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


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
        if not _is_time(word.get("start")) or not _is_time(word.get("end")):
            continue
        usable.append(word)
    return usable


def _nearest_word(words: list[dict], target: float, field: str) -> dict:
    """Pick the word whose ``field`` is closest to ``target``.

    Ties go to the earlier boundary so the result never depends on the order
    words happen to arrive in.
    """
    return min(
        words,
        key=lambda word: (
            abs(float(word[field]) - target),
            float(word[field]),
        ),
    )


def _tokens(text: str) -> list[str]:
    """Split text into case-folded word tokens, ignoring punctuation."""
    return _TOKEN_RE.findall(text.casefold())


def _phrase_span(
    words: list[dict], phrase: str, target: float, field: str
) -> tuple[float, float] | None:
    """Return the span of the ``phrase`` occurrence closest to ``target``.

    ``phrase`` is matched token-by-token against the transcript words, ignoring
    case and punctuation. The chosen occurrence's first-word start and
    last-word end are returned, or ``None`` when the phrase is empty or absent.
    """
    tokens = _tokens(phrase)
    if not tokens:
        return None

    flat: list[tuple[str, int]] = []
    for index, word in enumerate(words):
        for token in _tokens(str(word.get("word", ""))):
            flat.append((token, index))

    matches: list[tuple[float, float, tuple[float, float]]] = []
    size = len(tokens)
    for position in range(len(flat) - size + 1):
        window = flat[position : position + size]
        if [token for token, _ in window] != tokens:
            continue
        first_index = window[0][1]
        last_index = window[-1][1]
        span = (
            float(words[first_index]["start"]),
            float(words[last_index]["end"]),
        )
        anchor = span[0] if field == "start" else span[1]
        matches.append((abs(anchor - target), anchor, span))

    if not matches:
        return None

    matches.sort(key=lambda match: (match[0], match[1]))
    return matches[0][2]


def snap_clips(clips: Iterable[object], words: Iterable[object]) -> list[dict]:
    """Snap every clip to word boundaries, honouring LLM word anchors.

    A clip's start moves to the start of its ``first_word`` phrase and its end
    to the end of its ``last_word`` phrase, choosing the occurrence nearest the
    reported timestamp. Missing or unmatched anchors fall back to the nearest
    word. ``content`` is copied through and never influences the choice. A clip
    whose snapped end is not after its snapped start is dropped and logged.
    Input order is preserved.
    """
    usable_words = _usable_words(words)
    snapped: list[dict] = []

    for index, clip in enumerate(clips or [], start=1):
        if not isinstance(clip, Mapping):
            continue

        start = clip.get("start")
        end = clip.get("end")
        if not _is_time(start) or not _is_time(end):
            continue

        start = float(start)
        end = float(end)
        first_anchor = clip.get("first_word")
        last_anchor = clip.get("last_word")

        if usable_words:
            start_span = (
                _phrase_span(usable_words, first_anchor, start, "start")
                if isinstance(first_anchor, str)
                else None
            )
            if start_span is not None:
                start = start_span[0]
            else:
                start = float(_nearest_word(usable_words, start, "start")["start"])

            end_span = (
                _phrase_span(usable_words, last_anchor, end, "end")
                if isinstance(last_anchor, str)
                else None
            )
            if end_span is not None:
                end = end_span[1]
            else:
                end = float(_nearest_word(usable_words, end, "end")["end"])

        if end <= start:
            print(
                f"Dropped clip {index}: snapped end {end:.3f}s "
                f"is not after snapped start {start:.3f}s."
            )
            continue

        content = clip.get("content", "")
        if not isinstance(content, str):
            content = ""

        result = {"start": start, "end": end, "content": content}
        if isinstance(first_anchor, str) and first_anchor:
            result["first_word"] = first_anchor
        if isinstance(last_anchor, str) and last_anchor:
            result["last_word"] = last_anchor
        snapped.append(result)

    return snapped


def snap_clips_file(
    clips: Iterable[object],
    words: Iterable[object],
    workdir: str | Path,
    force: bool = False,
) -> Path:
    """Snap clips and write them to ``<workdir>/clips_snapped.json``.

    An existing output is reused unless ``force`` is true.
    """
    workdir_path = Path(workdir)
    output_path = workdir_path / CLIPS_SNAPPED_FILENAME

    if stage_done(output_path, force):
        log_cached(SNAPPED_STAGE_NAME)
        return output_path

    snapped = snap_clips(clips, words)

    workdir_path.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".json.tmp")
    try:
        temporary_path.write_text(
            json.dumps(snapped, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary_path.replace(output_path)
    except OSError as exc:
        temporary_path.unlink(missing_ok=True)
        raise UserError(f"Could not write snapped clips: {exc}") from None

    return output_path
