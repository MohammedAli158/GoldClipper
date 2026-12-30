"""Tests for word-boundary snapping."""

import json

from clipper.snapping import CLIPS_SNAPPED_FILENAME, snap_clips, snap_clips_file


def _word(text, start, end):
    return {"word": text, "start": start, "end": end}


def _clip(start, end, content="text"):
    return {"start": start, "end": end, "content": content}


WORDS = [
    _word("one", 0.0, 1.0),
    _word("two", 10.0, 11.0),
]


def test_clip_start_mid_word_snaps_to_that_word_start():
    snapped = snap_clips([_clip(0.4, 11.0)], WORDS)

    assert snapped == [{"start": 0.0, "end": 11.0, "content": "text"}]


def test_clip_end_mid_word_snaps_to_that_word_end():
    snapped = snap_clips([_clip(0.0, 0.6)], WORDS)

    assert snapped == [{"start": 0.0, "end": 1.0, "content": "text"}]


def test_each_boundary_uses_its_own_nearest_word():
    words = [_word("a", 0.0, 1.0), _word("b", 2.0, 3.0), _word("c", 20.0, 21.0)]

    snapped = snap_clips([_clip(2.9, 19.8)], words)

    assert snapped == [{"start": 2.0, "end": 21.0, "content": "text"}]


def test_content_is_copied_through_and_never_used_for_snapping():
    clips = [_clip(0.6, 9.4, "first"), _clip(0.6, 9.4, "second")]

    snapped = snap_clips(clips, WORDS)

    assert snapped == [
        {"start": 0.0, "end": 11.0, "content": "first"},
        {"start": 0.0, "end": 11.0, "content": "second"},
    ]


def test_non_string_content_becomes_empty():
    snapped = snap_clips([_clip(0.0, 1.0, None)], WORDS)

    assert snapped == [{"start": 0.0, "end": 1.0, "content": ""}]


def test_collapsed_clip_is_dropped_and_logged(capsys):
    snapped = snap_clips([_clip(9.8, 0.2)], WORDS)

    assert snapped == []
    assert "Dropped clip 1" in capsys.readouterr().out


def test_only_collapsed_clips_are_dropped_and_order_is_kept():
    clips = [
        _clip(0.2, 0.8, "keep one"),
        _clip(9.8, 0.2, "drop me"),
        _clip(10.2, 10.8, "keep two"),
    ]

    snapped = snap_clips(clips, WORDS)

    assert snapped == [
        {"start": 0.0, "end": 1.0, "content": "keep one"},
        {"start": 10.0, "end": 11.0, "content": "keep two"},
    ]


def test_no_usable_words_leaves_clips_unchanged():
    clips = [_clip(1.25, 3.5, "same")]

    assert snap_clips(clips, []) == clips
    assert snap_clips(clips, [{"word": "bad", "start": None, "end": 2}]) == clips


def test_invalid_clips_are_ignored():
    clips = [None, "nope", _clip("1", 2), _clip(True, 2), _clip(0.0, 1.0, "ok")]

    assert snap_clips(clips, WORDS) == [
        {"start": 0.0, "end": 1.0, "content": "ok"}
    ]


def test_snap_clips_file_writes_the_snapped_list(tmp_path):
    output = snap_clips_file([_clip(0.4, 9.6)], WORDS, tmp_path)

    assert output == tmp_path / CLIPS_SNAPPED_FILENAME
    assert json.loads(output.read_text(encoding="utf-8")) == [
        {"start": 0.0, "end": 11.0, "content": "text"}
    ]


def test_snap_clips_file_reuses_cache_and_force_rewrites(tmp_path, capsys):
    first = snap_clips_file([_clip(0.4, 9.6)], WORDS, tmp_path)
    original = first.read_text(encoding="utf-8")

    cached = snap_clips_file([_clip(10.0, 10.1)], WORDS, tmp_path)

    assert cached == first
    assert first.read_text(encoding="utf-8") == original
    assert "Reusing cached work: word-boundary snapping." in capsys.readouterr().out

    snap_clips_file([_clip(10.0, 10.1)], WORDS, tmp_path, force=True)

    assert json.loads(first.read_text(encoding="utf-8")) == [
        {"start": 10.0, "end": 11.0, "content": "text"}
    ]


def test_snap_clips_file_writes_empty_list_when_every_clip_collapses(tmp_path):
    output = snap_clips_file([_clip(9.8, 0.2)], WORDS, tmp_path)

    assert json.loads(output.read_text(encoding="utf-8")) == []
    assert not (tmp_path / "clips_snapped.json.tmp").exists()


def test_first_word_anchor_snaps_to_the_phrase_not_the_nearest_word():
    words = [
        _word("the", 9.9, 10.1),
        _word("real", 10.2, 10.3),
        _word("hook", 10.5, 10.9),
        _word("ends", 20.0, 20.5),
    ]
    clip = {"start": 10.25, "end": 20.4, "content": "", "first_word": "the real hook"}

    snapped = snap_clips([clip], words)

    assert snapped == [
        {
            "start": 9.9,
            "end": 20.5,
            "content": "",
            "first_word": "the real hook",
        }
    ]


def test_last_word_anchor_snaps_to_the_phrase_end():
    words = [
        _word("start", 0.0, 0.5),
        _word("thank", 19.0, 19.5),
        _word("you", 19.6, 20.0),
        _word("bye", 20.1, 20.4),
    ]
    clip = {"start": 0.0, "end": 20.3, "content": "", "last_word": "thank you"}

    snapped = snap_clips([clip], words)

    assert snapped == [
        {"start": 0.0, "end": 20.0, "content": "", "last_word": "thank you"}
    ]


def test_anchor_matching_ignores_case_and_punctuation():
    words = [_word("Hello,", 1.0, 1.5), _word("WORLD!", 1.6, 2.0)]
    clip = {
        "start": 1.2,
        "end": 1.9,
        "content": "",
        "first_word": "hello",
        "last_word": "world",
    }

    snapped = snap_clips([clip], words)

    assert snapped == [
        {
            "start": 1.0,
            "end": 2.0,
            "content": "",
            "first_word": "hello",
            "last_word": "world",
        }
    ]


def test_repeated_anchor_uses_the_occurrence_nearest_the_timestamp():
    words = [_word("go", 0.0, 0.5), _word("go", 50.0, 50.5)]
    clip = {"start": 49.8, "end": 50.4, "content": "", "first_word": "go", "last_word": "go"}

    snapped = snap_clips([clip], words)

    assert snapped == [
        {
            "start": 50.0,
            "end": 50.5,
            "content": "",
            "first_word": "go",
            "last_word": "go",
        }
    ]


def test_unmatched_anchor_falls_back_to_nearest_word():
    clip = {
        "start": 0.4,
        "end": 10.6,
        "content": "",
        "first_word": "ghost",
        "last_word": "phantom",
    }

    snapped = snap_clips([clip], WORDS)

    assert snapped == [
        {
            "start": 0.0,
            "end": 11.0,
            "content": "",
            "first_word": "ghost",
            "last_word": "phantom",
        }
    ]


def test_non_string_anchor_is_ignored():
    clip = {"start": 0.4, "end": 10.6, "content": "", "first_word": 5}

    snapped = snap_clips([clip], WORDS)

    assert snapped == [{"start": 0.0, "end": 11.0, "content": ""}]
