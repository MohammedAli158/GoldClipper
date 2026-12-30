"""Two-pass clip selection: candidates -> snap -> hard filters -> rank -> top N.

``select_clips`` asks the LLM for candidate clips per overlapping transcript
chunk, snaps them to word boundaries, applies hard filters (duration, empty
text, weak openers), asks for one global virality ranking, then keeps the
highest-scoring non-overlapping clips above a minimum score. The chosen clips
are written to ``<workdir>/clips.json``.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from .chunking import chunk_transcript_overlapping
from .errors import UserError
from .prompts import MAX_CLIP_SECONDS, MIN_CLIP_SECONDS
from .snapping import snap_clips
from .videos import log_cached, stage_done

CLIPS_FILENAME = "clips.json"
EMPTY_NOTICE = "No clips were selected. Wrote an empty clips.json."

MIN_SEC = MIN_CLIP_SECONDS
MAX_SEC = MAX_CLIP_SECONDS
MIN_SCORE = 7
TOP_N = 6
MAX_OVERLAP = 0.3
DEFAULT_CHUNK_SECONDS = 180.0
DEFAULT_OVERLAP_SECONDS = 60.0
BAD_OPENERS = frozenset(
    {
        "and",
        "but",
        "so",
        "because",
        "also",
        "which",
        "or",
        "then",
    }
)
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _is_number(value: object) -> bool:
    """True for a finite real number, but never for a bool."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _clamp(value: float, video_duration: float) -> float:
    return max(0.0, min(float(video_duration), value))


def validate_clips(items: Iterable[object], video_duration: float) -> list[dict]:
    """Validate and clamp raw LLM items, keeping only usable ones in order.

    An item is kept only when it is an object with numeric ``start`` and
    ``end`` values and, after both are clamped into ``[0, video_duration]``,
    still satisfies ``start < end``.
    """
    clips: list[dict] = []

    for item in items or []:
        if not isinstance(item, Mapping):
            continue

        start = item.get("start")
        end = item.get("end")
        if not _is_number(start) or not _is_number(end):
            continue

        start = _clamp(float(start), video_duration)
        end = _clamp(float(end), video_duration)
        if start >= end:
            continue

        content = item.get("content", "")
        if not isinstance(content, str):
            content = ""

        clip = {"start": start, "end": end, "content": content}
        for key in ("first_word", "last_word"):
            value = item.get(key, "")
            if isinstance(value, str) and value:
                clip[key] = value
        clips.append(clip)

    return clips


def _clip_text(
    segments: list[dict],
    words: list[dict],
    start: float,
    end: float,
) -> str:
    """Rebuild the spoken text inside ``[start, end)`` from Whisper words."""
    parts: list[str] = []
    for word in words:
        if not isinstance(word, Mapping):
            continue
        moment = word.get("start")
        if not _is_number(moment):
            continue
        if start - 0.05 <= float(moment) < end:
            text = str(word.get("word", "")).strip()
            if text:
                parts.append(text)

    if not parts:
        for segment in segments:
            if not isinstance(segment, Mapping):
                continue
            seg_start = segment.get("start")
            seg_end = segment.get("end", seg_start)
            if not _is_number(seg_start) or not _is_number(seg_end):
                continue
            if float(seg_end) > start and float(seg_start) < end:
                text = str(segment.get("text", "")).strip()
                if text:
                    parts.append(text)

    return " ".join(parts).strip()


def _first_token(text: str) -> str:
    match = _TOKEN_RE.search(text)
    return match.group(0).casefold() if match else ""


def passes_hard_filters(clip: Mapping, text: str) -> bool:
    """Reject clips outside the duration window, empty, or starting weakly."""
    start = float(clip["start"])
    end = float(clip["end"])
    if not MIN_SEC <= end - start <= MAX_SEC:
        return False
    if not text.strip():
        return False
    return _first_token(text) not in BAD_OPENERS


def overlaps(first: Mapping, second: Mapping) -> bool:
    """True when the clips overlap by more than ``MAX_OVERLAP`` of the shorter."""
    shared = min(float(first["end"]), float(second["end"])) - max(
        float(first["start"]), float(second["start"])
    )
    shorter = min(
        float(first["end"]) - float(first["start"]),
        float(second["end"]) - float(second["start"]),
    )
    if shorter <= 0:
        return False
    return shared > MAX_OVERLAP * shorter


def _chunk_windows(
    segments: list[dict], chunk_seconds: float
) -> list[str]:
    if chunk_seconds <= 0:
        raise UserError("chunk_minutes must be greater than 0.")
    overlap = min(DEFAULT_OVERLAP_SECONDS, chunk_seconds / 2.0)
    return chunk_transcript_overlapping(segments, chunk_seconds, overlap)


def _rank_scores(
    raw_scores: Iterable[object], candidate_count: int
) -> dict[int, float]:
    scores: dict[int, float] = {}
    for item in raw_scores or []:
        if not isinstance(item, Mapping):
            continue
        clip_id = item.get("id")
        score = item.get("score")
        if isinstance(clip_id, bool) or not isinstance(clip_id, int):
            continue
        if not 0 <= clip_id < candidate_count:
            continue
        if not _is_number(score):
            continue
        scores[clip_id] = float(score)
    return scores


def _choose(
    candidates: list[dict],
    raw_scores: Iterable[object],
) -> list[dict]:
    scores = _rank_scores(raw_scores, len(candidates))
    if not scores:
        raise UserError("Ranking call returned no usable scores.")

    ranked = sorted(
        (
            {**candidate, "score": scores[index]}
            for index, candidate in enumerate(candidates)
            if index in scores
        ),
        key=lambda clip: (-clip["score"], clip["start"]),
    )

    chosen: list[dict] = []
    for candidate in ranked:
        if candidate["score"] < MIN_SCORE:
            break
        if len(chosen) == TOP_N:
            break
        if any(overlaps(candidate, other) for other in chosen):
            continue
        chosen.append(candidate)
    return chosen


def select_clips(
    segments: Iterable[dict],
    words: Iterable[dict],
    call_fn,
    video_duration: float,
    workdir: str | Path,
    force: bool = False,
    *,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
) -> Path:
    """Select the best clips with a two-pass candidate -> rank flow.

    ``call_fn(kind, text)`` is invoked with ``kind == "candidates"`` for each
    overlapping transcript chunk and with ``kind == "rank"`` once for the
    global ranking of all snapped, filtered candidates.
    """
    workdir_path = Path(workdir)
    output_path = workdir_path / CLIPS_FILENAME

    if stage_done(output_path, force):
        log_cached("clip selection")
        return output_path

    segment_list = [
        segment for segment in segments if isinstance(segment, Mapping)
    ]
    word_list = [word for word in words if isinstance(word, Mapping)]

    raw_candidates: list[dict] = []
    for chunk in _chunk_windows(segment_list, float(chunk_seconds)):
        raw_candidates.extend(
            validate_clips(call_fn("candidates", chunk), video_duration)
        )

    snapped = snap_clips(raw_candidates, word_list)
    candidates: list[dict] = []
    for clip in snapped:
        text = _clip_text(
            segment_list, word_list, float(clip["start"]), float(clip["end"])
        )
        if passes_hard_filters(clip, text):
            candidates.append({**clip, "text": text})

    chosen: list[dict] = []
    if candidates:
        listing = "\n\n".join(
            f'id {index}: {candidate["text"]}'
            for index, candidate in enumerate(candidates)
        )
        raw_scores = call_fn("rank", listing)
        chosen = _choose(candidates, raw_scores)

    chosen.sort(key=lambda clip: float(clip["start"]))
    clips: list[dict] = []
    for clip in chosen:
        item = {
            "start": float(clip["start"]),
            "end": float(clip["end"]),
            "content": clip["text"],
        }
        for key in ("first_word", "last_word"):
            value = clip.get(key, "")
            if isinstance(value, str) and value:
                item[key] = value
        clips.append(item)

    workdir_path.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".json.tmp")
    try:
        temporary_path.write_text(
            json.dumps(clips, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary_path.replace(output_path)
    except OSError as exc:
        temporary_path.unlink(missing_ok=True)
        raise UserError(f"Could not write clips: {exc}") from None

    if not clips:
        print(EMPTY_NOTICE)

    return output_path
