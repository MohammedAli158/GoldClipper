"""Clip-relative timestamp shifting.

``shift_words`` rebases the words of one clip so the clip starts at zero.
``shift_clip_words_file`` writes one ``<workdir>/clips/clip_XXX_words.json``
file per clip (1-based, zero-padded to three digits) and is called by the
pipeline.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Iterable, Mapping
from pathlib import Path

from .errors import UserError
from .videos import log_cached, stage_done

CLIPS_DIRNAME = "clips"
CLIP_WORDS_TEMPLATE = "clip_{index:03d}_words.json"
EPSILON = 1e-6
TIME_EPSILON = EPSILON


def _is_time(value: object) -> bool:
    """True for a finite real number, but never for a bool."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def clip_words_filename(index: int) -> str:
    """Return the zero-padded clip words filename for a 1-based index."""
    return CLIP_WORDS_TEMPLATE.format(index=index)


def shift_words(
    words: Iterable[object], clip_start: float, clip_end: float
) -> list[dict]:
    """Keep the words fully inside a clip and shift them to start at zero.

    A word is kept only when its start is at or after ``clip_start`` and its
    end is at or before ``clip_end``. Its times are then reduced by
    ``clip_start``. Any shifted time outside ``[0, clip_end - clip_start]``
    (beyond a ``1e-6`` float tolerance) raises ``AssertionError``.
    """
    start_offset = float(clip_start)
    end_offset = float(clip_end)
    duration = end_offset - start_offset

    shifted: list[dict] = []
    for index, word in enumerate(words or [], start=1):
        if not isinstance(word, Mapping):
            continue

        start = word.get("start")
        end = word.get("end")
        if not _is_time(start) or not _is_time(end):
            continue

        start = float(start)
        end = float(end)
        if start < start_offset or end > end_offset:
            continue

        new_start = start - start_offset
        new_end = end - start_offset

        if new_start < -EPSILON:
            raise AssertionError(
                f"Shifted start for word {index} has a negative time: "
                f"{new_start:.9f}s."
            )
        if new_start > duration + EPSILON:
            raise AssertionError(
                f"Shifted start for word {index} is past the clip end: "
                f"{new_start:.9f}s > {duration:.9f}s."
            )
        if new_end < -EPSILON:
            raise AssertionError(
                f"Shifted end for word {index} has a negative time: "
                f"{new_end:.9f}s."
            )
        if new_end > duration + EPSILON:
            raise AssertionError(
                f"Shifted end for word {index} is past the clip end: "
                f"{new_end:.9f}s > {duration:.9f}s."
            )

        shifted.append(
            {
                "word": str(word.get("word", "")),
                "start": new_start,
                "end": new_end,
            }
        )

    return shifted


def shift_clip_words_file(
    clips: Iterable[object],
    words: Iterable[object],
    workdir: str | Path,
    force: bool = False,
) -> list[Path]:
    """Write shifted words for every clip to ``<workdir>/clips``.

    Files are named ``clip_001_words.json``, ``clip_002_words.json``, ... in
    clip order. A clip with non-numeric times is skipped but still consumes its
    index. Existing files are reused unless ``force`` is true.
    """
    clips_dir = Path(workdir) / CLIPS_DIRNAME
    word_list = list(words or [])
    written: list[Path] = []

    for index, clip in enumerate(clips or [], start=1):
        if not isinstance(clip, Mapping):
            continue

        start = clip.get("start")
        end = clip.get("end")
        if not _is_time(start) or not _is_time(end):
            continue

        output_path = clips_dir / clip_words_filename(index)
        if stage_done(output_path, force):
            log_cached("clip word shifting")
            written.append(output_path)
            continue

        shifted = shift_words(word_list, float(start), float(end))

        clips_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_suffix(".json.tmp")
        try:
            temporary_path.write_text(
                json.dumps(shifted, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(output_path)
        except OSError as exc:
            temporary_path.unlink(missing_ok=True)
            raise UserError(f"Could not write clip words: {exc}") from None

        written.append(output_path)

    return written


write_clip_words = shift_clip_words_file
