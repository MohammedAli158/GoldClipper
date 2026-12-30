"""Face detection helpers."""

from __future__ import annotations

import math
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from .errors import UserError

FACE_MODEL_FILENAME = "blaze_face_short_range.tflite"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
DEFAULT_FPS = 30.0
MODEL_CACHE_DIR = Path.home() / ".cache" / "clipper"


def _model_path() -> Path:
    """Return the cached face model, downloading it once if needed."""
    path = MODEL_CACHE_DIR / FACE_MODEL_FILENAME
    if path.is_file() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".download")
    try:
        with urllib.request.urlopen(FACE_MODEL_URL, timeout=60) as response:
            with partial.open("wb") as handle:
                shutil.copyfileobj(response, handle)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise UserError(
            "Could not download the MediaPipe face detection model. "
            "Check your internet connection and try again."
        ) from exc

    partial.replace(path)
    return path


def _create_face_detector() -> Any:
    """Build a MediaPipe face detector using the cached model."""
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions

    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=str(_model_path()))
    )
    return FaceDetector.create_from_options(options)


def _largest_face_center(detector: Any, frame_bgr: np.ndarray) -> float | None:
    """Return the horizontal center of the largest face, or None."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(frame_rgb),
    )
    result = detector.detect(image)
    detections = result.detections
    if not detections:
        return None

    largest = max(
        detections,
        key=lambda detection: (
            detection.bounding_box.width * detection.bounding_box.height
        ),
    )
    box = largest.bounding_box
    return float(box.origin_x) + box.width / 2.0


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` to the inclusive range ``[low, high]``."""
    return max(low, min(high, value))


def build_crop_path(
    track: list[tuple[float, float | None]],
    src_w: float,
    src_h: float,
    fps: float,
    duration: float,
    smoothing: float,
    max_pan_px_per_sec: float,
) -> list[float]:
    """Build one horizontal crop position per output frame.

    The crop keeps the full source height and a 9:16 width. Each frame uses the
    latest face sample at or before that frame's time; ``None`` samples hold the
    last known position and a video with no face at all stays centered. The raw
    positions are smoothed with an exponential moving average and the movement
    is then limited to ``max_pan_px_per_sec / fps`` pixels per frame.
    """
    if src_w <= 0 or src_h <= 0:
        raise UserError("Source width and height must be greater than zero.")
    if fps <= 0:
        raise UserError("fps must be greater than zero.")
    if duration < 0:
        raise UserError("duration must not be negative.")
    if max_pan_px_per_sec < 0:
        raise UserError("max_pan_px_per_sec must not be negative.")

    crop_w = src_h * 9.0 / 16.0
    max_x = max(0.0, src_w - crop_w)
    center_x = _clamp((src_w - crop_w) / 2.0, 0.0, max_x)

    frame_count = int(round(duration * fps))
    if frame_count <= 0:
        return []

    half_crop = crop_w / 2.0
    sample_times: list[float] = []
    sample_xs: list[float | None] = []
    last_x: float | None = None
    for sample_time, center in track:
        sample_times.append(float(sample_time))
        if center is None:
            sample_xs.append(last_x)
        else:
            last_x = _clamp(float(center) - half_crop, 0.0, max_x)
            sample_xs.append(last_x)

    strength = _clamp(float(smoothing), 0.0, 1.0)
    alpha = 1.0 - strength
    max_step = max_pan_px_per_sec / fps

    path: list[float] = []
    previous: float | None = None
    sample_index = -1
    for frame in range(frame_count):
        frame_time = frame / fps
        while (
            sample_index + 1 < len(sample_times)
            and sample_times[sample_index + 1] <= frame_time + 1e-9
        ):
            sample_index += 1

        target = sample_xs[sample_index] if sample_index >= 0 else None
        if target is None:
            target = center_x

        if previous is None:
            current = target
        else:
            current = alpha * target + (1.0 - alpha) * previous
            delta = current - previous
            if abs(delta) > max_step:
                current = previous + math.copysign(max_step, delta)

        current = _clamp(current, 0.0, max_x)
        path.append(current)
        previous = current

    return path


def detect_face_track(
    video_path: str | Path,
    start: float,
    end: float,
    fps_sample: float = 5,
) -> list[tuple[float, float | None]]:
    """Detect one face position per sample, for the clip range only.

    Times are seconds relative to ``start``. Each sample holds the horizontal
    center of the largest face in source pixels, or ``None`` when no face is
    found.
    """
    if end <= start:
        return []
    if fps_sample <= 0:
        raise UserError("fps_sample must be greater than zero.")

    capture = cv2.VideoCapture(str(video_path))
    detector = None
    try:
        if not capture.isOpened():
            raise UserError(f"Could not open video for face detection: {video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = DEFAULT_FPS

        start_frame = max(0, int(round(start * fps)))
        end_frame = int(round(end * fps))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames > 0:
            end_frame = min(end_frame, total_frames)
        if end_frame <= start_frame:
            return []

        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        step = max(1, int(round(fps / fps_sample)))
        detector = _create_face_detector()

        samples: list[tuple[float, float | None]] = []
        index = start_frame
        next_sample = start_frame
        while index < end_frame:
            if index >= next_sample:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                timestamp = round((index - start_frame) / fps, 3)
                center = _largest_face_center(detector, frame)
                samples.append((timestamp, center))
                next_sample = index + step
            else:
                if not capture.grab():
                    break
            index += 1

        return samples
    finally:
        if detector is not None:
            detector.close()
        capture.release()
