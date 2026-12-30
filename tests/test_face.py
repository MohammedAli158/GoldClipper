"""Tests for face detection."""

import io
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import clipper.face as face_module
from clipper.errors import UserError
from clipper.face import _largest_face_center, detect_face_track


class FakeCapture:
    def __init__(self, fps=30.0, total=300, opened=True):
        self.fps = fps
        self.total = total
        self.opened = opened
        self.pos = 0
        self.released = False
        self.reads = 0
        self.grabs = 0

    def isOpened(self):
        return self.opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self.total
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return self.pos
        return 0

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self.pos = int(value)
            return True
        return False

    def grab(self):
        if self.pos >= self.total:
            return False
        self.pos += 1
        self.grabs += 1
        return True

    def read(self):
        if not self.grab():
            return False, None
        self.reads += 1
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self, centers=None, detections=None, error=None):
        self.centers = centers
        self.detections = detections or []
        self.error = error
        self.calls = 0
        self.closed = False

    def detect(self, image):
        self.calls += 1
        if self.error is not None:
            raise self.error
        if self.centers is not None:
            detection = _detection(self.centers[self.calls - 1], 10)
            return SimpleNamespace(detections=[detection])
        return SimpleNamespace(detections=list(self.detections))

    def close(self):
        self.closed = True


def _detection(center_x, width, height=10.0):
    box = SimpleNamespace(
        origin_x=int(center_x - width / 2),
        origin_y=0,
        width=int(width),
        height=int(height),
    )
    return SimpleNamespace(bounding_box=box)


def _install_capture(monkeypatch, capture):
    monkeypatch.setattr(face_module.cv2, "VideoCapture", lambda path: capture)


def test_largest_face_is_used():
    detections = [
        _detection(10, 8, 8),
        _detection(80, 40, 50),
        _detection(30, 20, 20),
    ]
    detector = FakeDetector(detections=detections)

    center = _largest_face_center(detector, np.zeros((20, 120, 3), np.uint8))

    assert center == 80.0


def test_missing_face_returns_none():
    detector = FakeDetector(detections=[])
    assert _largest_face_center(detector, np.zeros((8, 8, 3), np.uint8)) is None


def test_detect_samples_about_five_per_second(monkeypatch):
    capture = FakeCapture(fps=30.0, total=300)
    detector = FakeDetector(centers=[100, 110, 120, 130, 140])
    _install_capture(monkeypatch, capture)
    monkeypatch.setattr(face_module, "_create_face_detector", lambda: detector)

    samples = detect_face_track("clip.mp4", start=2.0, end=3.0, fps_sample=5)

    assert [t for t, _ in samples] == [0.0, 0.2, 0.4, 0.6, 0.8]
    assert [x for _, x in samples] == [100.0, 110.0, 120.0, 130.0, 140.0]
    assert capture.reads == 5
    assert capture.grabs == 5 + 25
    assert capture.released is True
    assert detector.closed is True


def test_detect_reads_only_clip_range(monkeypatch):
    capture = FakeCapture(fps=10.0, total=100)
    detector = FakeDetector(centers=[50, 60, 70, 80, 90])
    _install_capture(monkeypatch, capture)
    monkeypatch.setattr(face_module, "_create_face_detector", lambda: detector)

    samples = detect_face_track("clip.mp4", start=5.0, end=6.0, fps_sample=5)

    assert capture.pos >= 60
    assert [t for t, _ in samples] == [0.0, 0.2, 0.4, 0.6, 0.8]
    assert detector.calls == 5


def test_no_face_in_clip_returns_none_positions(monkeypatch):
    capture = FakeCapture(fps=30.0, total=300)
    detector = FakeDetector(detections=[])
    _install_capture(monkeypatch, capture)
    monkeypatch.setattr(face_module, "_create_face_detector", lambda: detector)

    samples = detect_face_track("clip.mp4", start=0.0, end=0.2)

    assert samples == [(0.0, None)]


def test_capture_and_detector_released_on_detector_error(monkeypatch):
    capture = FakeCapture(fps=30.0, total=300)
    detector = FakeDetector(error=RuntimeError("boom"))
    _install_capture(monkeypatch, capture)
    monkeypatch.setattr(face_module, "_create_face_detector", lambda: detector)

    with pytest.raises(RuntimeError, match="boom"):
        detect_face_track("clip.mp4", start=0.0, end=1.0)

    assert capture.released is True
    assert detector.closed is True


def test_unopened_capture_raises(monkeypatch):
    capture = FakeCapture(opened=False)
    _install_capture(monkeypatch, capture)

    with pytest.raises(UserError, match="Could not open video"):
        detect_face_track("clip.mp4", start=0.0, end=1.0)

    assert capture.released is True


def test_end_before_start_returns_empty(monkeypatch):
    calls = []
    monkeypatch.setattr(
        face_module.cv2, "VideoCapture", lambda path: calls.append(path)
    )

    assert detect_face_track("clip.mp4", start=2.0, end=1.0) == []
    assert calls == []


def test_invalid_sample_rate_raises():
    with pytest.raises(UserError, match="fps_sample"):
        detect_face_track("clip.mp4", start=0.0, end=1.0, fps_sample=0)


def test_model_is_downloaded_once(monkeypatch, tmp_path):
    downloads = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _urlopen(url, timeout):
        downloads.append(url)
        return Response(b"model-bytes")

    monkeypatch.setattr(face_module, "MODEL_CACHE_DIR", tmp_path)
    monkeypatch.setattr(face_module.urllib.request, "urlopen", _urlopen)

    first = face_module._model_path()
    second = face_module._model_path()

    assert first == second == tmp_path / face_module.FACE_MODEL_FILENAME
    assert first.read_bytes() == b"model-bytes"
    assert len(downloads) == 1


def test_model_download_failure_raises(monkeypatch, tmp_path):
    def _urlopen(url, timeout):
        raise OSError("offline")

    monkeypatch.setattr(face_module, "MODEL_CACHE_DIR", tmp_path)
    monkeypatch.setattr(face_module.urllib.request, "urlopen", _urlopen)

    with pytest.raises(UserError, match="Could not download"):
        face_module._model_path()
    assert not (tmp_path / face_module.FACE_MODEL_FILENAME).exists()
