"""Transcript chunking helpers."""

from __future__ import annotations

from collections.abc import Iterable


def _line(segment: dict) -> str:
    start = float(segment["start"])
    text = str(segment.get("text", "")).strip()
    return f"[{start:.2f}] {text}"


def _end(segment: dict) -> float:
    """Return the segment end, falling back to its start when it is unusable."""
    try:
        return float(segment["end"])
    except (KeyError, TypeError, ValueError):
        return float(segment["start"])


def _range_line(segment: dict) -> str:
    start = float(segment["start"])
    end = _end(segment)
    text = str(segment.get("text", "")).strip()
    return f"[{start:.2f}-{end:.2f}] {text}"


def chunk_transcript_overlapping(
    segments: Iterable[dict],
    chunk_seconds: float,
    overlap_seconds: float,
) -> list[str]:
    """Split segments into overlapping chunks with ``[start-end] text`` lines.

    Each chunk covers ``chunk_seconds`` from its window start. The next window
    starts ``chunk_seconds - overlap_seconds`` later, so an overlap at least as
    long as the longest allowed clip keeps clips from being cut by a boundary.
    Chunks split only at segment boundaries and preserve absolute times.
    """
    items = list(segments)
    if not items:
        return []

    window = float(chunk_seconds)
    overlap = max(0.0, float(overlap_seconds))
    step = window - overlap
    if window <= 0:
        raise ValueError("chunk_seconds must be positive")
    if step <= 0:
        step = window / 2.0

    chunk_start = float(items[0]["start"])
    last_end = max(_end(segment) for segment in items)
    chunks: list[str] = []

    while chunk_start < last_end:
        part = [
            _range_line(segment)
            for segment in items
            if chunk_start
            <= float(segment["start"])
            < chunk_start + window
        ]
        if part:
            chunks.append("\n".join(part))
        if chunk_start + window >= last_end:
            break
        chunk_start += step

    return chunks


def chunk_transcript(segments: Iterable[dict], chunk_minutes: float) -> list[str]:
    """Split transcript segments into prompt-sized chunks at segment boundaries.

    Each chunk is newline-joined ``[start] text`` lines where ``start`` is the
    absolute segment start in seconds. A new chunk starts before a segment when
    including it would push the chunk's span (from the chunk's first segment
    start to this segment's end) past ``chunk_minutes``. Segments are never
    split, dropped, duplicated or overlapped, so a single segment longer than
    the limit still forms its own over-limit chunk.
    """
    chunk_seconds = float(chunk_minutes) * 60.0
    chunks: list[str] = []
    lines: list[str] = []
    chunk_start: float | None = None

    for segment in segments:
        start = float(segment["start"])
        end = _end(segment)
        if chunk_start is None:
            chunk_start = start
        elif end > chunk_start + chunk_seconds:
            chunks.append("\n".join(lines))
            lines = []
            chunk_start = start
        lines.append(_line(segment))

    if lines:
        chunks.append("\n".join(lines))

    return chunks
