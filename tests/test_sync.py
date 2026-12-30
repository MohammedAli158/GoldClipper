"""Slow end-to-end audio/video sync measurement (Phase 20).

A test source with a full-frame flash and a beep at the same timestamp is
rendered through ``render_clip`` starting mid-video. The flash is found in the
output frames and the beep onset in the output audio; their distance must be
below one frame duration.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from clipper.ass import build_ass
from clipper.render import render_clip

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")

FPS = 24
WIDTH = 640
HEIGHT = 360
SAMPLE_RATE = 48000
SOURCE_DURATION = 4.0
FLASH_TIME = 2.0
BEEP_TIME = 2.0
BEEP_DURATION = 0.1
CLIP_START = 1.5
CLIP_END = 2.5
CROP_X = 200.0

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        FFMPEG is None or FFPROBE is None,
        reason="ffmpeg/ffprobe not installed",
    ),
]


def _make_source(path: Path) -> None:
    """Write a source with one white frame and one beep at BEEP_TIME."""
    flash_frame = int(round(FLASH_TIME * FPS))
    beep_delay_ms = int(round(BEEP_TIME * 1000))
    filter_complex = (
        f"[0:v]drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill"
        f":enable='eq(n\\,{flash_frame})'[v];"
        f"[1:a]adelay={beep_delay_ms}"
        f",apad=whole_dur={SOURCE_DURATION}[a]"
    )
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={WIDTH}x{HEIGHT}:r={FPS}:d={SOURCE_DURATION}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=1000:sample_rate={SAMPLE_RATE}"
            f":duration={BEEP_DURATION}",
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            str(SOURCE_DURATION),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def _flash_time(path: Path) -> float:
    """Return the time of the first white frame in the rendered clip."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise AssertionError(f"Could not open rendered clip: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not fps > 0:
            raise AssertionError("Rendered clip has no usable frame rate")
        index = -1
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            index += 1
            if float(frame.mean()) >= 200.0:
                return index / fps
    finally:
        capture.release()
    raise AssertionError("No flash frame found in the rendered clip")


def _beep_time(path: Path) -> float:
    """Return the onset of the beep in the rendered clip's audio."""
    result = subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if samples.size == 0:
        raise AssertionError("Rendered clip has no decodable audio")

    peak = float(np.max(np.abs(samples)))
    threshold = max(0.05, peak * 0.5)
    above = np.nonzero(np.abs(samples) >= threshold)[0]
    if above.size == 0:
        raise AssertionError("No beep found in the rendered audio")
    return int(above[0]) / SAMPLE_RATE


def test_audio_and_video_stay_within_one_frame(tmp_path):
    source = tmp_path / "source.mp4"
    _make_source(source)

    ass_path = tmp_path / "captions.ass"
    ass_path.write_text(
        build_ass([], {"position": "bottom"}, "Arimo"), encoding="utf-8"
    )

    frame_count = int(round((CLIP_END - CLIP_START) * FPS))
    crop_path = [CROP_X] * frame_count
    out_path = tmp_path / "clip.mp4"

    render_clip(
        source,
        CLIP_START,
        CLIP_END,
        ass_path,
        crop_path,
        out_path,
        "libx264",
    )

    flash = _flash_time(out_path)
    beep = _beep_time(out_path)
    offset = abs(flash - beep)
    frame_duration = 1.0 / FPS

    print(
        f"\nMeasured A/V offset: {offset * 1000:.2f} ms "
        f"(one frame at {FPS} fps = {frame_duration * 1000:.2f} ms)"
    )

    assert offset < frame_duration
