"""Tests for transcript chunking."""

from clipper.chunking import (
    chunk_transcript,
    chunk_transcript_overlapping,
)


def _segment(start: float, end: float, text: str) -> dict:
    return {"start": start, "end": end, "text": text}


def test_empty_input_returns_no_chunks():
    assert chunk_transcript([], 12) == []


def test_single_segment_is_one_chunk_with_absolute_time():
    chunks = chunk_transcript([_segment(1.5, 2.5, "hello")], 12)

    assert chunks == ["[1.50] hello"]


def test_single_huge_segment_is_not_split():
    segments = [_segment(0.0, 3600.0, "a very long segment")]

    chunks = chunk_transcript(segments, 1)

    assert chunks == ["[0.00] a very long segment"]


def test_absolute_times_are_preserved_across_chunks():
    segments = [
        _segment(0.0, 1.0, "one"),
        _segment(30.0, 31.0, "two"),
        _segment(90.0, 91.0, "three"),
        _segment(150.0, 151.0, "four"),
    ]

    chunks = chunk_transcript(segments, 1)

    assert chunks == [
        "[0.00] one\n[30.00] two",
        "[90.00] three",
        "[150.00] four",
    ]


def test_segment_crossing_the_limit_moves_to_the_next_chunk():
    segments = [
        _segment(0.0, 1.0, "a"),
        _segment(59.99, 60.5, "b"),
        _segment(60.0, 61.0, "c"),
    ]

    chunks = chunk_transcript(segments, 1)

    assert chunks == [
        "[0.00] a",
        "[59.99] b\n[60.00] c",
    ]


def test_chunks_never_exceed_the_limit_when_segments_fit():
    segments = [_segment(float(start), float(start) + 5.0, f"s{start}") for start in range(0, 600, 10)]

    chunks = chunk_transcript(segments, 1)

    for chunk in chunks:
        starts = [float(line[1 : line.index("]")]) for line in chunk.splitlines()]
        assert starts[-1] + 5.0 - starts[0] <= 60.0 + 1e-9


def test_chunk_window_is_relative_to_the_chunk_start():
    segments = [
        _segment(100.0, 101.0, "a"),
        _segment(159.0, 160.0, "b"),
        _segment(161.0, 162.0, "c"),
    ]

    chunks = chunk_transcript(segments, 1)

    assert chunks == [
        "[100.00] a\n[159.00] b",
        "[161.00] c",
    ]


def test_no_segment_is_lost_or_duplicated():
    segments = [_segment(index * 5.0, index * 5.0 + 1.0, f"s{index}") for index in range(100)]

    chunks = chunk_transcript(segments, 1)
    lines = [line for chunk in chunks for line in chunk.splitlines()]

    assert len(lines) == len(segments)
    assert lines == [
        f"[{segment['start']:.2f}] {segment['text']}" for segment in segments
    ]


def test_fractional_chunk_minutes():
    segments = [
        _segment(0.0, 1.0, "a"),
        _segment(29.0, 30.0, "b"),
        _segment(30.0, 31.0, "c"),
    ]

    chunks = chunk_transcript(segments, 0.5)

    assert chunks == [
        "[0.00] a\n[29.00] b",
        "[30.00] c",
    ]


def test_segment_text_is_stripped_and_seconds_use_two_decimals():
    chunks = chunk_transcript([_segment(2.0, 3.0, "  hi  ")], 12)

    assert chunks == ["[2.00] hi"]


def test_overlapping_chunks_use_start_and_end_timestamps():
    segments = [_segment(0.0, 5.0, "one"), _segment(10.0, 15.0, "two")]

    chunks = chunk_transcript_overlapping(segments, 20.0, 10.0)

    assert chunks == [
        "[0.00-5.00] one\n[10.00-15.00] two",
    ]


def test_overlapping_chunks_repeat_segments_inside_the_overlap():
    segments = [
        _segment(0.0, 5.0, "a"),
        _segment(15.0, 20.0, "b"),
        _segment(35.0, 40.0, "c"),
        _segment(55.0, 60.0, "d"),
    ]

    chunks = chunk_transcript_overlapping(segments, 30.0, 15.0)

    assert chunks == [
        "[0.00-5.00] a\n[15.00-20.00] b",
        "[15.00-20.00] b\n[35.00-40.00] c",
        "[35.00-40.00] c\n[55.00-60.00] d",
    ]


def test_overlapping_chunks_empty_input_and_single_segment():
    assert chunk_transcript_overlapping([], 30.0, 15.0) == []
    assert chunk_transcript_overlapping(
        [_segment(1.0, 2.0, "only")], 30.0, 15.0
    ) == ["[1.00-2.00] only"]
