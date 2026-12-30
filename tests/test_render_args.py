"""Tests for the single-pass render command and frame piping."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

import clipper.render as render
from clipper.errors import UserError
from clipper.render import (
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    build_ffmpeg_args,
    clip_filename,
    clip_output_path,
)


def _values(args: list[str], flag: str) -> list[str]:
    return [args[index + 1] for index, item in enumerate(args[:-1]) if item == flag]


def _args(**overrides):
    kwargs = {
        "source": Path("input.mp4"),
        "clip_start": 1.5,
        "clip_end": 3.0,
        "ass_path": Path("captions.ass"),
        "fps": 30.0,
        "out_path": Path("out") / "clip_001_1.5-3.mp4",
        "encoder": "libx264",
        "fonts_dir": Path("fonts"),
    }
    kwargs.update(overrides)
    return build_ffmpeg_args(**kwargs)


def test_first_input_is_raw_bgr_video_from_the_pipe():
    args = _args()

    assert args[0] == "ffmpeg"
    assert "-y" in args
    assert _values(args, "-f") == ["rawvideo"]
    assert _values(args, "-i")[0] == "pipe:0"
    assert _values(args, "-s") == [f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}"]
    assert _values(args, "-r") == ["30"]
    assert _values(args, "-pix_fmt")[0] == "bgr24"


def test_second_input_is_the_seeked_original_for_audio():
    args = _args()

    assert _values(args, "-ss") == ["1.5"]
    assert _values(args, "-to") == ["3"]
    assert _values(args, "-i") == ["pipe:0", str(Path("input.mp4"))]


def test_video_and_audio_are_mapped_from_the_expected_inputs():
    args = _args()

    assert _values(args, "-map") == ["0:v:0", "1:a:0"]


def test_ass_filter_uses_the_captions_and_fonts_directory():
    args = _args()

    filter_spec = _values(args, "-vf")[0]
    assert filter_spec.startswith("ass=")
    assert "captions.ass" in filter_spec
    assert "fontsdir=fonts" in filter_spec


def test_filter_paths_escape_drive_letters_and_special_characters():
    args = _args(
        ass_path=Path("C:/My Fonts/[a],b;c.ass"),
        fonts_dir=Path("C:/My Fonts"),
    )

    filter_spec = _values(args, "-vf")[0]
    assert "C\\\\:/My Fonts" in filter_spec
    assert "\\[a\\]\\,b\\;c.ass" in filter_spec


def test_output_is_h264_aac_yuv420p_faststart():
    args = _args()

    assert _values(args, "-c:v") == ["libx264"]
    assert _values(args, "-crf") == ["18"]
    assert _values(args, "-preset") == ["slow"]
    assert _values(args, "-c:a") == ["aac"]
    assert _values(args, "-pix_fmt") == ["bgr24", "yuv420p"]
    assert _values(args, "-movflags") == ["+faststart"]
    assert args[-1] == str(Path("out") / "clip_001_1.5-3.mp4")


def test_fps_and_clip_times_are_formatted_without_trailing_zeros():
    args = _args(fps=29.97003, clip_start=0.0, clip_end=12.25)

    assert _values(args, "-r") == ["29.97003"]
    assert _values(args, "-ss") == ["0"]
    assert _values(args, "-to") == ["12.25"]


def test_clip_filename_and_path_follow_the_spec():
    assert clip_filename(1, 12.0, 18.5) == "clip_001_12-18.5.mp4"
    assert clip_output_path("output", 1, 12.0, 18.5) == (
        Path("output") / "clip_001_12-18.5.mp4"
    )


class _FakeCapture:
    def __init__(self, fps: float = 10.0, height: int = 108, width: int = 192):
        self.fps = fps
        self.height = height
        self.width = width
        self.reads = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def get(self, prop) -> float:
        if prop == render.cv2.CAP_PROP_FPS:
            return self.fps
        return 0.0

    def set(self, prop, value) -> bool:
        return True

    def read(self):
        self.reads += 1
        return True, np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


class _FakeStdin:
    def __init__(self, fail_write: bool = False):
        self.fail_write = fail_write
        self.chunks: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> None:
        if self.fail_write:
            raise BrokenPipeError("broken pipe")
        self.chunks.append(data)

    def close(self) -> None:
        self.closed = True


class _FakeProcess:
    def __init__(
        self,
        returncode: int = 0,
        stderr: bytes = b"",
        fail_write: bool = False,
    ):
        self.stdin = _FakeStdin(fail_write)
        self.stderr = io.BytesIO(stderr)
        self.returncode = returncode
        self.ended = False
        self.killed = False

    def kill(self) -> None:
        self.killed = True
        self.ended = True

    def wait(self, timeout=None) -> int:
        self.ended = True
        return self.returncode

    def poll(self):
        return self.returncode if self.ended else None


def _patch_render(monkeypatch, capture, process):
    monkeypatch.setattr(render.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(render.cv2, "VideoCapture", lambda path: capture)
    monkeypatch.setattr(render.subprocess, "Popen", lambda *a, **k: process)


def test_render_clip_reads_exactly_the_expected_number_of_frames(
    tmp_path, monkeypatch
):
    capture = _FakeCapture(fps=10.0)
    process = _FakeProcess(returncode=0)
    _patch_render(monkeypatch, capture, process)
    out = tmp_path / "out" / "clip.mp4"

    result = render.render_clip(
        tmp_path / "input.mp4",
        0.0,
        0.3,
        "captions.ass",
        [0.0, 0.0, 0.0],
        out,
        "libx264",
    )

    assert result == out
    assert capture.reads == 3
    assert len(process.stdin.chunks) == 3
    assert all(
        len(chunk) == OUTPUT_WIDTH * OUTPUT_HEIGHT * 3
        for chunk in process.stdin.chunks
    )
    assert capture.released is True


def test_render_clip_broken_pipe_raises_user_error_with_stderr_tail(
    tmp_path, monkeypatch
):
    capture = _FakeCapture(fps=10.0)
    process = _FakeProcess(
        returncode=1,
        stderr=b"ass: failed to parse subtitle file",
        fail_write=True,
    )
    _patch_render(monkeypatch, capture, process)
    out = tmp_path / "out" / "clip.mp4"

    with pytest.raises(UserError) as excinfo:
        render.render_clip(
            tmp_path / "input.mp4",
            0.0,
            0.3,
            "captions.ass",
            [0.0, 0.0, 0.0],
            out,
            "libx264",
        )

    assert "ass: failed to parse subtitle file" in str(excinfo.value)
    assert process.killed is True
    assert not out.exists()


def test_render_clip_non_zero_exit_raises_with_stderr_tail(tmp_path, monkeypatch):
    capture = _FakeCapture(fps=10.0)
    process = _FakeProcess(returncode=1, stderr=b"encoder not found")
    _patch_render(monkeypatch, capture, process)
    out = tmp_path / "out" / "clip.mp4"

    with pytest.raises(UserError) as excinfo:
        render.render_clip(
            tmp_path / "input.mp4",
            0.0,
            0.1,
            "captions.ass",
            [0.0],
            out,
            "libx264",
        )

    assert "encoder not found" in str(excinfo.value)
    assert not out.exists()
