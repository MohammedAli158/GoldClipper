"""Tests for video discovery, identity and cache helpers."""

import os
from pathlib import Path

import pytest

from clipper.errors import UserError
from clipper.videos import (
    find_videos,
    log_cached,
    output_dir_for,
    read_render_key,
    render_is_cached,
    render_key,
    stage_done,
    video_id,
    workdir_for,
    write_render_key,
)


def _make_video(path: Path, size: int = 10) -> Path:
    path.write_bytes(b"x" * size)
    return path


def test_find_videos_returns_supported_files(tmp_path):
    _make_video(tmp_path / "a.mp4")
    _make_video(tmp_path / "b.MOV")
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    (tmp_path / "subdir").mkdir()

    found = find_videos(tmp_path)
    assert [p.name for p in found] == ["a.mp4", "b.MOV"]


def test_find_videos_empty_folder_raises(tmp_path):
    with pytest.raises(UserError, match="No videos found"):
        find_videos(tmp_path)


def test_find_videos_explicit_unsupported_file_raises(tmp_path):
    bad = tmp_path / "clip.flv"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(UserError) as excinfo:
        find_videos(bad)

    message = str(excinfo.value)
    assert "clip.flv" in message
    assert ".mp4" in message


def test_find_videos_explicit_supported_file(tmp_path):
    video = _make_video(tmp_path / "single.mkv")
    assert find_videos(video) == [video]


def test_same_file_same_id(tmp_path):
    video = _make_video(tmp_path / "clip.mp4")
    assert video_id(video) == video_id(video)


def test_size_change_changes_id(tmp_path):
    video = _make_video(tmp_path / "clip.mp4", size=10)
    first = video_id(video)
    video.write_bytes(b"x" * 20)
    assert video_id(video) != first


def test_mtime_change_changes_id(tmp_path):
    video = _make_video(tmp_path / "clip.mp4")
    first = video_id(video)
    stat = video.stat()
    os.utime(video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert video_id(video) != first


def test_workdir_for_creates_directory(tmp_path):
    video = _make_video(tmp_path / "clip.mp4")
    workdir = workdir_for(video, tmp_path / "work")
    assert workdir.is_dir()
    assert workdir.name == video_id(video)


def test_output_dir_uses_video_name(tmp_path):
    video = _make_video(tmp_path / "clip.mp4")
    assert output_dir_for(video, tmp_path / "out") == tmp_path / "out" / "clip"


def test_stage_done_respects_force(tmp_path):
    output = _make_video(tmp_path / "stage.json")
    assert stage_done(output, force=False) is True
    assert stage_done(output, force=True) is False
    assert stage_done(tmp_path / "missing.json", force=False) is False


def test_render_key_changes_with_caption_option():
    config = {"font_size": 64, "text_color": "#FFFFFF"}
    assert render_key(config, "libx264") != render_key(
        {**config, "font_size": 48}, "libx264"
    )


def test_render_key_changes_with_encoder():
    config = {"font_size": 64}
    assert render_key(config, "libx264") != render_key(config, "nvenc")


def test_render_key_ignores_key_order():
    first = {"font_size": 64, "text_color": "#FFFFFF"}
    second = {"text_color": "#FFFFFF", "font_size": 64}
    assert render_key(first, "libx264") == render_key(second, "libx264")


def test_render_key_marker_roundtrip(tmp_path):
    workdir = tmp_path / "work"
    assert read_render_key(workdir) is None
    write_render_key(workdir, "abc123")
    assert read_render_key(workdir) == "abc123"


def test_render_is_cached_needs_matching_key_and_outputs(tmp_path):
    workdir = tmp_path / "work"
    output = _make_video(tmp_path / "clip.mp4")
    key = render_key({"font_size": 64}, "libx264")

    assert render_is_cached(workdir, key, [output]) is False

    write_render_key(workdir, key)
    assert render_is_cached(workdir, key, [output]) is True
    assert render_is_cached(workdir, "different", [output]) is False
    assert render_is_cached(workdir, key, [tmp_path / "missing.mp4"]) is False


def test_log_cached_prints_one_line(capsys):
    log_cached("transcription")
    assert capsys.readouterr().out.strip() == "Reusing cached work: transcription."
