"""Tests for the smoothed face crop path."""

import pytest

from clipper.errors import UserError
from clipper.face import build_crop_path

SRC_W = 1920.0
SRC_H = 1080.0
CROP_W = SRC_H * 9.0 / 16.0
MAX_X = SRC_W - CROP_W
CENTER_X = (SRC_W - CROP_W) / 2.0
HALF_CROP = CROP_W / 2.0


def _crop_x(center):
    return min(max(center - HALF_CROP, 0.0), MAX_X)


def test_empty_track_falls_back_to_center_crop():
    path = build_crop_path([], SRC_W, SRC_H, fps=10, duration=0.3, smoothing=0.0, max_pan_px_per_sec=1000)

    assert path == pytest.approx([CENTER_X] * 3)


def test_track_with_no_face_ever_falls_back_to_center_crop():
    track = [(0.0, None), (0.2, None), (0.4, None)]

    path = build_crop_path(track, SRC_W, SRC_H, fps=10, duration=0.5, smoothing=0.0, max_pan_px_per_sec=1000)

    assert path == pytest.approx([CENTER_X] * 5)


def test_gaps_hold_the_last_known_position():
    track = [(0.0, 500.0), (0.2, None), (0.4, 1200.0)]

    path = build_crop_path(track, SRC_W, SRC_H, fps=10, duration=0.6, smoothing=0.0, max_pan_px_per_sec=1e6)

    held = _crop_x(500.0)
    moved = _crop_x(1200.0)
    assert path == pytest.approx([held, held, held, held, moved, moved])


def test_positions_are_clamped_at_both_edges():
    track = [(0.0, 0.0), (0.5, SRC_W)]

    path = build_crop_path(track, SRC_W, SRC_H, fps=10, duration=0.7, smoothing=0.0, max_pan_px_per_sec=1e6)

    assert path[0] == 0.0
    assert path[-1] == MAX_X


def test_output_has_one_position_per_output_frame():
    path = build_crop_path(
        [(0.0, 900.0)], SRC_W, SRC_H, fps=30, duration=1.5, smoothing=0.5, max_pan_px_per_sec=1000
    )

    assert len(path) == 45


def test_max_pan_speed_is_never_exceeded():
    track = [(0.0, 500.0), (0.5, 1200.0)]
    fps = 10
    max_pan = 300.0

    path = build_crop_path(track, SRC_W, SRC_H, fps=fps, duration=2.0, smoothing=0.0, max_pan_px_per_sec=max_pan)

    allowed = max_pan / fps
    deltas = [abs(later - earlier) for earlier, later in zip(path, path[1:])]
    assert max(deltas) <= allowed + 1e-9


def test_face_jump_produces_a_glide_not_a_snap():
    track = [(0.0, 200.0), (0.5, 1500.0)]
    fps = 10

    path = build_crop_path(track, SRC_W, SRC_H, fps=fps, duration=2.0, smoothing=0.5, max_pan_px_per_sec=1e6)

    jump_frame = 5
    destination = _crop_x(1500.0)
    assert path[jump_frame] > path[jump_frame - 1]
    assert path[jump_frame] < destination - 50.0
    assert path[-1] == pytest.approx(destination, abs=1.0)


def test_zero_smoothing_follows_the_target_without_lag():
    track = [(0.0, 300.0), (0.5, 1300.0)]

    path = build_crop_path(track, SRC_W, SRC_H, fps=10, duration=0.7, smoothing=0.0, max_pan_px_per_sec=1e6)

    assert path[0] == pytest.approx(_crop_x(300.0))
    assert path[5] == pytest.approx(_crop_x(1300.0))


def test_negative_pan_speed_is_rejected():
    with pytest.raises(UserError, match="max_pan_px_per_sec"):
        build_crop_path([], SRC_W, SRC_H, fps=10, duration=1.0, smoothing=0.0, max_pan_px_per_sec=-1)


def test_non_positive_fps_is_rejected():
    with pytest.raises(UserError, match="fps"):
        build_crop_path([], SRC_W, SRC_H, fps=0, duration=1.0, smoothing=0.0, max_pan_px_per_sec=100)


def test_zero_duration_returns_empty_path():
    assert build_crop_path([], SRC_W, SRC_H, fps=30, duration=0.0, smoothing=0.5, max_pan_px_per_sec=100) == []


def test_crop_stays_inside_a_source_narrower_than_the_crop_width():
    path = build_crop_path([(0.0, 100.0)], src_w=300.0, src_h=1080.0, fps=10, duration=0.2, smoothing=0.0, max_pan_px_per_sec=100)

    assert path == pytest.approx([0.0, 0.0])


def test_track_times_map_to_output_frames_without_interpolation():
    track = [(0.0, 400.0), (0.3, 800.0)]

    path = build_crop_path(track, SRC_W, SRC_H, fps=10, duration=0.4, smoothing=0.0, max_pan_px_per_sec=1e6)

    assert path[:3] == pytest.approx([_crop_x(400.0)] * 3)
    assert path[3:] == pytest.approx([_crop_x(800.0)])
