"""Tests for NVENC probing and the libx264 fallback (Phase 19)."""

from __future__ import annotations

import subprocess

import clipper.render as render
from clipper.render import choose_encoder

NVENC_LINE = (
    " V....D h264_nvenc           NVIDIA NVENC H.264 encoder "
    "(codec h264)\n"
)
LIBX264_LINE = (
    " V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC "
    "(codec h264)\n"
)


def _completed(returncode: int = 0, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr
    )


def _patch_ffmpeg(monkeypatch, encoders_output: str, encode_ok: bool, calls: list):
    monkeypatch.setattr(render.shutil, "which", lambda name: "ffmpeg")

    def _fake_run(command, **kwargs):
        calls.append(command)
        if "-encoders" in command:
            return _completed(stdout=encoders_output)
        if encode_ok:
            return _completed(stdout="", stderr="")
        return _completed(
            returncode=1, stderr="Cannot load nvcuda.dll"
        )

    monkeypatch.setattr(render.subprocess, "run", _fake_run)


def test_libx264_is_the_default_without_probing(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("libx264 should not probe ffmpeg")

    monkeypatch.setattr(render.subprocess, "run", _fail)

    name, args = choose_encoder("libx264")

    assert name == "libx264"
    assert args == ["-c:v", "libx264", "-crf", "18", "-preset", "slow"]


def test_nvenc_is_used_when_listed_and_the_test_encode_works(monkeypatch):
    calls: list = []
    _patch_ffmpeg(
        monkeypatch,
        encoders_output=LIBX264_LINE + NVENC_LINE,
        encode_ok=True,
        calls=calls,
    )

    name, args = choose_encoder("nvenc")

    assert name == "h264_nvenc"
    assert args[0:2] == ["-c:v", "h264_nvenc"]
    assert len(calls) == 2
    assert "-encoders" in calls[0]
    assert "-frames:v" in calls[1] and "1" in calls[1]
    assert "h264_nvenc" in calls[1]
    assert calls[1][-3:] == ["-f", "null", "-"]


def test_nvenc_listed_but_failing_falls_back_with_a_warning(
    monkeypatch, capsys
):
    calls: list = []
    _patch_ffmpeg(
        monkeypatch,
        encoders_output=LIBX264_LINE + NVENC_LINE,
        encode_ok=False,
        calls=calls,
    )

    name, args = choose_encoder("nvenc")

    assert name == "libx264"
    assert args == ["-c:v", "libx264", "-crf", "18", "-preset", "slow"]
    assert any("-frames:v" in call for call in calls)
    captured = capsys.readouterr()
    assert "falling back to libx264" in captured.err


def test_nvenc_not_listed_falls_back_without_a_test_encode(monkeypatch, capsys):
    calls: list = []
    _patch_ffmpeg(
        monkeypatch,
        encoders_output=LIBX264_LINE,
        encode_ok=True,
        calls=calls,
    )

    name, args = choose_encoder("nvenc")

    assert name == "libx264"
    assert args == ["-c:v", "libx264", "-crf", "18", "-preset", "slow"]
    assert len(calls) == 1
    assert "-encoders" in calls[0]
    captured = capsys.readouterr()
    assert "not listed" in captured.err


def test_nvenc_without_ffmpeg_falls_back(monkeypatch, capsys):
    monkeypatch.setattr(render.shutil, "which", lambda name: None)

    name, args = choose_encoder("nvenc")

    assert name == "libx264"
    assert args == ["-c:v", "libx264", "-crf", "18", "-preset", "slow"]
    captured = capsys.readouterr()
    assert "ffmpeg was not found" in captured.err
