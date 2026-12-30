"""Tests for transcription time interpolation and the WhisperX wrapper."""

import json
from types import SimpleNamespace

import pytest

import clipper.transcription as transcription
from clipper.errors import UserError
from clipper.transcription import interpolate_missing_times, transcribe


def test_single_gap_is_filled_between_neighbours():
    words = [
        {"word": "a", "start": 0.0, "end": 1.0},
        {"word": "b", "start": None, "end": None},
        {"word": "c", "start": 2.0, "end": 3.0},
    ]

    result = interpolate_missing_times(words)

    assert result[1]["start"] == pytest.approx(1.0)
    assert result[1]["end"] == pytest.approx(2.0)


def test_run_of_gaps_is_spread_evenly():
    words = [
        {"word": "a", "start": 0.0, "end": 1.0},
        {"word": "b", "start": None, "end": None},
        {"word": "c", "start": None, "end": None},
        {"word": "d", "start": 3.0, "end": 4.0},
    ]

    result = interpolate_missing_times(words)

    assert result[1]["start"] == pytest.approx(1.0)
    assert result[1]["end"] == pytest.approx(2.0)
    assert result[2]["start"] == pytest.approx(2.0)
    assert result[2]["end"] == pytest.approx(3.0)


def test_gap_at_start_starts_at_zero():
    words = [
        {"word": "a", "start": None, "end": None},
        {"word": "b", "start": 1.0, "end": 2.0},
    ]

    result = interpolate_missing_times(words)

    assert result[0]["start"] == pytest.approx(0.0)
    assert result[0]["end"] == pytest.approx(1.0)


def test_gap_at_end_collapses_to_previous_end():
    words = [
        {"word": "a", "start": 0.0, "end": 1.0},
        {"word": "b", "start": None, "end": None},
    ]

    result = interpolate_missing_times(words)

    assert result[1]["start"] == pytest.approx(1.0)
    assert result[1]["end"] == pytest.approx(1.0)


def test_one_sided_missing_times_keep_the_known_value():
    words = [
        {"word": "a", "start": None, "end": 0.5},
        {"word": "b", "start": 1.0, "end": 2.0},
        {"word": "c", "start": 2.5, "end": None},
    ]

    result = interpolate_missing_times(words)

    assert result[0]["start"] == pytest.approx(0.0)
    assert result[0]["end"] == pytest.approx(0.5)
    assert result[2]["start"] == pytest.approx(2.5)
    assert result[2]["end"] == pytest.approx(2.5)


def test_all_missing_words_become_zero_length():
    words = [
        {"word": "a", "start": None, "end": None},
        {"word": "b", "start": None, "end": None},
    ]

    result = interpolate_missing_times(words)

    assert [word["start"] for word in result] == [0.0, 0.0]
    assert [word["end"] for word in result] == [0.0, 0.0]


def test_no_words_are_dropped_and_input_is_not_modified():
    words = [
        {"word": "a", "start": 0.0, "end": 1.0},
        {"word": "b", "start": None, "end": None},
    ]

    result = interpolate_missing_times(words)

    assert len(result) == len(words)
    assert words[1]["start"] is None
    assert words[1]["end"] is None


def test_empty_input():
    assert interpolate_missing_times([]) == []


def _fake_whisperx(calls):
    def load_model(*args, **kwargs):
        calls["load_model"] += 1
        return SimpleNamespace(
            transcribe=lambda audio, **options: {
                "segments": [{"start": 0.0, "end": 1.5, "text": "hi there"}],
                "language": "en",
            }
        )

    def load_align_model(language, device):
        return object(), {"language": language}

    def align(segments, model, metadata, audio, device, **kwargs):
        return {
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.5,
                    "text": "hi there",
                    "words": [
                        {"word": "hi", "start": 0.0, "end": 0.5},
                        {"word": "there", "start": None, "end": None},
                        {"word": "friend", "start": 1.0, "end": 1.5},
                    ],
                }
            ]
        }

    return SimpleNamespace(
        load_model=load_model,
        load_audio=lambda path: "audio",
        load_align_model=load_align_model,
        align=align,
    )


def test_transcribe_writes_transcript_and_caches(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    calls = {"load_model": 0}
    fake = _fake_whisperx(calls)

    monkeypatch.setattr(transcription, "_whisperx", lambda: fake)
    monkeypatch.setattr(transcription, "_cuda_available", lambda: False)

    path = transcribe(audio, tmp_path, {"whisper_model": "small"})

    assert path == tmp_path / "transcript.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    words = payload["segments"][0]["words"]
    assert [word["word"] for word in words] == ["hi", "there", "friend"]
    assert words[1]["start"] == pytest.approx(0.5)
    assert words[1]["end"] == pytest.approx(1.0)
    assert all(word["start"] <= word["end"] for word in words)
    assert transcription.FIRST_RUN_MESSAGE in capsys.readouterr().out

    transcribe(audio, tmp_path, {"whisper_model": "small"})
    assert calls["load_model"] == 1

    transcribe(audio, tmp_path, {"whisper_model": "small"}, force=True)
    assert calls["load_model"] == 2


def test_transcribe_missing_audio_raises(tmp_path):
    with pytest.raises(UserError, match="Audio file not found"):
        transcribe(tmp_path / "missing.wav", tmp_path, {})
