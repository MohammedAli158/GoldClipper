"""Tests for audio extraction."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import clipper.audio as audio_module
from clipper.audio import extract_audio
from clipper.errors import UserError

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def _completed(returncode: int, stderr: str = ""):
    return subprocess.CompletedProcess(
        args=["ffmpeg"], returncode=returncode, stdout="", stderr=stderr
    )


def test_cached_audio_is_reused(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"cached")

    def _fail(*args, **kwargs):
        raise AssertionError("ffmpeg should not run for cached audio")

    monkeypatch.setattr(audio_module.subprocess, "run", _fail)
    assert extract_audio(tmp_path / "clip.mp4", tmp_path) == audio


def test_force_reextracts_with_expected_arguments(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"stale")
    calls = []

    def _fake_run(command, **kwargs):
        calls.append(command)
        return _completed(0)

    monkeypatch.setattr(audio_module.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(audio_module.subprocess, "run", _fake_run)

    assert extract_audio(tmp_path / "clip.mp4", tmp_path, force=True) == audio
    assert len(calls) == 1
    command = calls[0]
    assert command[:3] == ["ffmpeg", "-y", "-i"]
    assert "-vn" in command
    assert command[command.index("-ac") + 1] == "1"
    assert command[command.index("-ar") + 1] == "16000"
    assert command[command.index("-c:a") + 1] == "pcm_s16le"
    assert command[-1] == str(audio)


def test_missing_ffmpeg_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_module.shutil, "which", lambda name: None)
    with pytest.raises(UserError, match="ffmpeg not found"):
        extract_audio(tmp_path / "clip.mp4", tmp_path)


def test_non_zero_exit_raises_and_removes_partial_file(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"

    def _fake_run(command, **kwargs):
        audio.write_bytes(b"partial")
        return _completed(1, stderr="Invalid data found")

    monkeypatch.setattr(audio_module.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(audio_module.subprocess, "run", _fake_run)

    with pytest.raises(UserError, match="ffmpeg failed"):
        extract_audio(tmp_path / "clip.mp4", tmp_path)
    assert not audio.exists()


def test_no_space_left_adds_disk_hint(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_module.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(
        audio_module.subprocess,
        "run",
        lambda command, **kwargs: _completed(1, stderr="No space left on device"),
    )

    with pytest.raises(UserError, match="disk is full"):
        extract_audio(tmp_path / "clip.mp4", tmp_path)


def _probe(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels,sample_rate:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def _video_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


@pytest.mark.skipif(
    FFMPEG is None or FFPROBE is None, reason="ffmpeg/ffprobe not installed"
)
def test_extract_audio_on_short_video(tmp_path):
    video = tmp_path / "short.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "0.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(video),
        ],
        check=True,
        capture_output=True,
    )

    audio = extract_audio(video, tmp_path / "work")
    assert audio == tmp_path / "work" / "audio.wav"

    probe = _probe(audio)
    stream = probe["streams"][0]
    assert stream["channels"] == 1
    assert int(stream["sample_rate"]) == 16000

    audio_duration = float(probe["format"]["duration"])
    assert abs(audio_duration - _video_duration(video)) <= 0.1
