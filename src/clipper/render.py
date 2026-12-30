"""Video rendering helpers."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import cv2

from .errors import UserError
from .fonts_util import FONTS_DIR

OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
STDERR_TAIL_CHARS = 2000
DEFAULT_ENCODER = "libx264"
LIBX264_ARGS = ("-c:v", "libx264", "-crf", "18", "-preset", "slow")
NVENC_ENCODER = "h264_nvenc"
NVENC_ARGS = ("-c:v", "h264_nvenc", "-preset", "slow", "-cq", "18")


def _format_number(value: float) -> str:
    """Format a number for ffmpeg without needless trailing zeros."""
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.6f}".rstrip("0").rstrip(".")


def _format_seconds(value: float) -> str:
    """Format a clip time for use in an output filename."""
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _escape_filter_path(value: str | Path) -> str:
    """Escape a path so it can be used inside an ffmpeg filter argument.

    Backslashes are normalised to forward slashes (accepted by ffmpeg on every
    platform). Colons are escaped for both filter-parsing levels (hence two
    backslashes, which also handles Windows drive letters); the filtergraph
    special characters get one backslash.
    """
    text = Path(value).as_posix().replace("\\", "/")
    text = text.replace(":", "\\\\:")
    for char in (",", "[", "]", ";"):
        text = text.replace(char, "\\" + char)
    return text


def clip_filename(number: int, start: float, end: float) -> str:
    """Return the spec filename for one clip, e.g. ``clip_001_12-18.5.mp4``."""
    return (
        f"clip_{int(number):03d}_{_format_seconds(start)}"
        f"-{_format_seconds(end)}.mp4"
    )


def clip_output_path(
    output_dir: str | Path, number: int, start: float, end: float
) -> Path:
    """Return the full output path for one clip inside ``output_dir``."""
    return Path(output_dir) / clip_filename(number, start, end)


def _video_codec_args(encoder: str) -> list[str]:
    """Return the video codec arguments for the requested encoder."""
    if encoder == "libx264":
        return list(LIBX264_ARGS)
    return ["-c:v", encoder]


def _warn_encoder_fallback(reason: str) -> None:
    """Print the NVENC fallback warning without failing the render."""
    print(
        f"Warning: {reason}; falling back to {DEFAULT_ENCODER}.",
        file=sys.stderr,
    )


def _nvenc_is_listed(ffmpeg: str) -> bool:
    """Return True when ``ffmpeg -encoders`` lists ``h264_nvenc``."""
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and NVENC_ENCODER in result.stdout


def _nvenc_test_encode(ffmpeg: str) -> bool:
    """Return True when a one-frame NVENC test encode succeeds."""
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:r=25:d=0.04",
            "-frames:v",
            "1",
            "-c:v",
            NVENC_ENCODER,
            "-pix_fmt",
            "yuv420p",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def choose_encoder(requested: str = DEFAULT_ENCODER) -> tuple[str, list[str]]:
    """Pick a usable video encoder and return its name and codec arguments.

    ``libx264`` is the default. ``nvenc`` is only used when ffmpeg lists
    ``h264_nvenc`` and a one-frame test encode actually succeeds; otherwise a
    warning is printed and the render falls back to ``libx264``.
    """
    if requested != "nvenc":
        return DEFAULT_ENCODER, list(LIBX264_ARGS)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        _warn_encoder_fallback("ffmpeg was not found to test NVENC")
        return DEFAULT_ENCODER, list(LIBX264_ARGS)

    if not _nvenc_is_listed(ffmpeg):
        _warn_encoder_fallback("h264_nvenc is not listed by ffmpeg")
        return DEFAULT_ENCODER, list(LIBX264_ARGS)

    if not _nvenc_test_encode(ffmpeg):
        _warn_encoder_fallback("the h264_nvenc test encode failed")
        return DEFAULT_ENCODER, list(LIBX264_ARGS)

    return NVENC_ENCODER, list(NVENC_ARGS)


def build_ffmpeg_args(
    source: str | Path,
    clip_start: float,
    clip_end: float,
    ass_path: str | Path,
    fps: float,
    out_path: str | Path,
    encoder: str = DEFAULT_ENCODER,
    *,
    fonts_dir: str | Path = FONTS_DIR,
    width: int = OUTPUT_WIDTH,
    height: int = OUTPUT_HEIGHT,
    video_args: Sequence[str] | None = None,
) -> list[str]:
    """Build the single ffmpeg command for one clip.

    Input 0 is raw BGR video on stdin; input 1 is the original file, seeked to
    the clip range for its audio. The video gets the ASS filter with the
    bundled fonts directory. The output is H.264/AAC MP4.
    """
    filter_spec = (
        f"ass={_escape_filter_path(ass_path)}"
        f":fontsdir={_escape_filter_path(fonts_dir)}"
    )

    codec_args = (
        list(video_args) if video_args is not None else _video_codec_args(encoder)
    )
    args = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        _format_number(fps),
        "-i",
        "pipe:0",
        "-ss",
        _format_number(clip_start),
        "-to",
        _format_number(clip_end),
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        filter_spec,
        *codec_args,
        "-c:a",
        "aac",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    return args


def _stderr_tail(data: bytes | str | None) -> str:
    """Return the last part of ffmpeg's stderr as text."""
    if data is None:
        return ""
    if isinstance(data, bytes):
        data = data.decode("utf-8", "replace")
    return data.strip()[-STDERR_TAIL_CHARS:]


def _frame_bytes(frame, crop_path: Sequence[float], index: int) -> bytes:
    """Crop one source frame to 9:16 and resize it to the output size."""
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        raise UserError("Encountered an empty video frame while rendering.")

    crop_w = min(width, int(round(height * 9.0 / 16.0)))
    if crop_w <= 0:
        raise UserError("The crop width is zero; check the source video.")

    position = crop_path[index] if index < len(crop_path) else crop_path[-1]
    x = int(round(position))
    x = max(0, min(x, width - crop_w))

    cropped = frame[:, x : x + crop_w]
    interpolation = (
        cv2.INTER_AREA if cropped.shape[1] >= OUTPUT_WIDTH else cv2.INTER_LINEAR
    )
    resized = cv2.resize(
        cropped, (OUTPUT_WIDTH, OUTPUT_HEIGHT), interpolation=interpolation
    )
    return resized.tobytes()


def _stop_process(process: subprocess.Popen) -> None:
    """Close stdin and stop a running ffmpeg process."""
    stdin = process.stdin
    if stdin is not None and not stdin.closed:
        try:
            stdin.close()
        except OSError:
            pass
    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=10)
    except (subprocess.TimeoutExpired, OSError):
        pass


def render_clip(
    source: str | Path,
    clip_start: float,
    clip_end: float,
    ass_path: str | Path,
    crop_path: Sequence[float],
    out_path: str | Path,
    encoder: str = DEFAULT_ENCODER,
) -> Path:
    """Render one clip in a single ffmpeg pass, without intermediate files.

    Frames are read with OpenCV from the clip range, cropped using
    ``crop_path`` (one horizontal crop position per output frame) and resized
    to 1080x1920. The raw BGR frames are piped into one ffmpeg process that
    also reads the original file for audio and burns the ASS captions.
    """
    source_path = Path(source)
    output_path = Path(out_path)
    if clip_end <= clip_start:
        raise UserError("Clip end must be greater than clip start.")
    if len(crop_path) == 0:
        raise UserError("The crop path is empty; cannot render the clip.")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise UserError(
            "ffmpeg not found on PATH. Install ffmpeg and run the pipeline again."
        )

    capture = cv2.VideoCapture(str(source_path))
    process: subprocess.Popen | None = None
    try:
        if not capture.isOpened():
            raise UserError(f"Could not open video for rendering: {source_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            raise UserError(
                f"Could not read a valid frame rate from {source_path.name}."
            )

        frame_count = int(round((clip_end - clip_start) * fps))
        if frame_count <= 0:
            raise UserError("The clip is shorter than one frame.")

        start_frame = max(0, int(round(clip_start * fps)))
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        encoder_name, video_args = choose_encoder(encoder)
        args = build_ffmpeg_args(
            source_path,
            clip_start,
            clip_end,
            ass_path,
            fps,
            output_path,
            encoder_name,
            video_args=video_args,
        )
        args[0] = ffmpeg
        output_path.parent.mkdir(parents=True, exist_ok=True)

        process = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert process.stdin is not None

        for index in range(frame_count):
            ok, frame = capture.read()
            if not ok or frame is None:
                _stop_process(process)
                output_path.unlink(missing_ok=True)
                raise UserError(
                    f"Video ended before frame {index + 1} of {frame_count} "
                    f"while rendering {source_path.name}."
                )

            buffer = _frame_bytes(frame, crop_path, index)
            try:
                process.stdin.write(buffer)
            except (BrokenPipeError, OSError):
                _stop_process(process)
                stderr = process.stderr.read() if process.stderr else None
                output_path.unlink(missing_ok=True)
                tail = _stderr_tail(stderr)
                message = "ffmpeg stopped before the clip finished."
                if tail:
                    message += f"\nffmpeg said:\n{tail}"
                raise UserError(message) from None

        process.stdin.close()
        stderr = process.stderr.read() if process.stderr else None
        returncode = process.wait()

        if returncode != 0:
            output_path.unlink(missing_ok=True)
            tail = _stderr_tail(stderr)
            message = f"ffmpeg failed to render {output_path.name}."
            if tail:
                message += f"\nffmpeg said:\n{tail}"
            raise UserError(message)

        return output_path
    finally:
        capture.release()
        if process is not None:
            _stop_process(process)
            if process.stderr is not None and not process.stderr.closed:
                process.stderr.close()
