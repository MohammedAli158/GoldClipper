"""Tests for the run summary CSV file."""

import csv

import pytest

from clipper.summary import COLUMNS, SUMMARY_FILENAME, build_rows, write_summary


def _clip(start, end, content="llm text"):
    return {"start": start, "end": end, "content": content}


def _word(text, start, end):
    return {"word": text, "start": start, "end": end}


WORDS = [
    _word("before", 0.0, 1.0),
    _word("one", 2.0, 2.5),
    _word("two", 2.6, 3.0),
    _word("three", 3.1, 4.0),
    _word("after", 5.0, 6.0),
]


def _read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def test_writes_clips_csv_in_the_output_dir(tmp_path):
    output = write_summary(tmp_path, [], [])

    assert output == tmp_path / SUMMARY_FILENAME
    assert output.name == "clips.csv"


def test_header_columns_are_exact(tmp_path):
    output = write_summary(tmp_path, [], [])

    assert _read_rows(output) == [list(COLUMNS)]
    assert list(COLUMNS) == ["number", "start_sec", "end_sec", "text"]


def test_file_starts_with_a_utf8_bom(tmp_path):
    output = write_summary(tmp_path, [_clip(2.0, 4.0)], WORDS)

    assert output.read_bytes().startswith(b"\xef\xbb\xbf")


def test_numbers_are_one_based_in_clip_order(tmp_path):
    clips = [_clip(2.0, 4.0), _clip(2.0, 3.0), _clip(5.0, 6.0)]

    rows = _read_rows(write_summary(tmp_path, clips, WORDS))[1:]

    assert [row[0] for row in rows] == ["1", "2", "3"]


def test_text_is_rebuilt_from_words_not_the_llm_content(tmp_path):
    output = write_summary(tmp_path, [_clip(2.0, 4.0, "IGNORED")], WORDS)

    row = _read_rows(output)[1]

    assert row == ["1", "2", "4", "one two three"]
    assert "IGNORED" not in output.read_text(encoding="utf-8-sig")


def test_words_outside_the_clip_range_are_excluded(tmp_path):
    output = write_summary(tmp_path, [_clip(2.0, 4.0)], WORDS)

    text = _read_rows(output)[1][3]

    assert text == "one two three"
    assert "before" not in text
    assert "after" not in text


def test_words_touching_the_clip_boundaries_are_included(tmp_path):
    output = write_summary(tmp_path, [_clip(2.0, 4.0)], [_word("edge", 2.0, 4.0)])

    assert _read_rows(output)[1][3] == "edge"


def test_words_straddling_a_boundary_are_excluded(tmp_path):
    words = [_word("straddle", 1.8, 2.2), _word("ok", 2.2, 3.0)]

    output = write_summary(tmp_path, [_clip(2.0, 3.0)], words)

    assert _read_rows(output)[1][3] == "ok"


def test_commas_and_quotes_round_trip_through_csv(tmp_path):
    words = [_word('hello, "world"', 1.0, 2.0)]
    output = write_summary(tmp_path, [_clip(1.0, 2.0)], words)

    row = _read_rows(output)[1]

    assert len(row) == 4
    assert row[3] == 'hello, "world"'


def test_unicode_is_preserved(tmp_path):
    words = [_word("नमस्ते", 1.0, 2.0), _word("dünya", 2.0, 3.0)]

    output = write_summary(tmp_path, [_clip(1.0, 3.0)], words)

    assert _read_rows(output)[1][3] == "नमस्ते dünya"


def test_invalid_words_are_ignored(tmp_path):
    words = [None, "nope", _word("bad", None, 2.0), _word("ok", 2.0, 3.0)]

    output = write_summary(tmp_path, [_clip(2.0, 3.0)], words)

    assert _read_rows(output)[1][3] == "ok"


def test_invalid_clips_are_skipped_but_keep_numbering(tmp_path):
    clips = [
        _clip(2.0, 4.0),
        {"start": "bad", "end": 4.0},
        _clip(2.0, 3.0),
    ]

    rows = _read_rows(write_summary(tmp_path, clips, WORDS))[1:]

    assert [row[0] for row in rows] == ["1", "3"]


def test_no_clips_writes_only_the_header(tmp_path):
    output = write_summary(tmp_path, [], WORDS)

    assert _read_rows(output) == [list(COLUMNS)]


def test_output_directory_is_created(tmp_path):
    output = write_summary(tmp_path / "nested" / "dir", [], [])

    assert output.is_file()


def test_times_are_trimmed_to_at_most_three_decimals():
    rows = build_rows([_clip(12, 18.5)], [])

    assert rows[1][1:3] == ["12", "18.5"]


@pytest.mark.parametrize("start,end", [(True, 2.0), (1.0, False), (None, 2.0)])
def test_non_numeric_clip_times_are_skipped(start, end):
    assert build_rows([_clip(start, end)], []) == [list(COLUMNS)]
