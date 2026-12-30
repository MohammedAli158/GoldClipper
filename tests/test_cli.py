"""Tests for the command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import clipper.cli as cli
import pytest

from clipper.audio import AUDIO_FILENAME
from clipper.selection import CLIPS_FILENAME
from clipper.snapping import CLIPS_SNAPPED_FILENAME
from clipper.transcription import TRANSCRIPT_FILENAME
from clipper.videos import workdir_for


def _make_video(tmp_path: Path, name: str = "clip.mp4") -> Path:
    video = tmp_path / name
    video.write_bytes(b"not a real video")
    return video


def _write_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"font_family": "Arimo", "encoder": "libx264"}),
        encoding="utf-8",
    )
    return path


def _capture_run(monkeypatch: pytest.MonkeyPatch) -> dict:
    seen: dict = {}

    def fake_process(videos, cfg, force=False, **kwargs):
        seen["videos"] = videos
        seen["config"] = cfg
        seen["force"] = force
        seen.update(kwargs)
        return []

    monkeypatch.setattr(cli, "process_videos", fake_process)
    return seen


def test_list_fonts_prints_sorted_families(capsys):
    assert cli.main(["list-fonts"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines == sorted(lines)
    assert "Arimo" in lines


def test_run_help_lists_input_out_config_force_and_overrides(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["run", "--help"])

    assert excinfo.value.code == 0
    output = capsys.readouterr().out
    for flag in ("--out", "--config", "--force", "--font-family", "--no-bold"):
        assert flag in output


def test_top_level_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])

    assert excinfo.value.code == 0
    output = capsys.readouterr().out
    for command in ("run", "transcribe", "select", "render", "list-fonts"):
        assert command in output


def test_default_command_is_run(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    seen = _capture_run(monkeypatch)
    monkeypatch.setattr(
        cli, "load_config", lambda path, overrides=None: {"font_family": "Arimo"}
    )

    assert cli.main([str(video)]) == 0

    assert seen["videos"] == [video]
    assert seen["force"] is False


def test_run_without_inputs_uses_the_input_folder(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    video = _make_video(input_dir)
    seen = _capture_run(monkeypatch)
    monkeypatch.setattr(cli, "_default_input_dir", lambda: input_dir)
    monkeypatch.setattr(
        cli, "load_config", lambda path, overrides=None: {"font_family": "Arimo"}
    )

    assert cli.main([]) == 0

    assert seen["videos"] == [video]


def test_config_overrides_map_one_to_one(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    config = _write_config(tmp_path)
    seen = _capture_run(monkeypatch)

    result = cli.main(
        [
            "--config",
            str(config),
            "--font-size",
            "48",
            "--no-bold",
            "--animation",
            "pop",
            "--seconds-per-group",
            "1.5",
            "--encoder",
            "nvenc",
            str(video),
        ]
    )

    assert result == 0
    saved = seen["config"]
    assert saved["font_size"] == 48
    assert saved["bold"] is False
    assert saved["animation"] == "pop"
    assert saved["seconds_per_group"] == 1.5
    assert saved["encoder"] == "nvenc"
    assert saved["font_family"] == "Arimo"


def test_force_and_out_are_forwarded(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    config = _write_config(tmp_path)
    seen = _capture_run(monkeypatch)
    out_dir = tmp_path / "out"

    result = cli.main(
        [
            "run",
            "--config",
            str(config),
            "--out",
            str(out_dir),
            "--force",
            str(video),
        ]
    )

    assert result == 0
    assert seen["force"] is True
    assert Path(seen["out_root"]) == out_dir


def test_user_error_prints_the_message_and_exits_non_zero(tmp_path, capsys):
    video = _make_video(tmp_path)

    result = cli.main(
        ["run", "--config", str(tmp_path / "missing.json"), str(video)]
    )

    assert result == 1
    assert "Config file not found" in capsys.readouterr().err


def test_transcribe_extracts_audio_then_transcribes(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    config = _write_config(tmp_path)
    monkeypatch.setattr(cli, "_workdir_root", lambda: tmp_path / "work")
    workdir = workdir_for(video, tmp_path / "work")
    calls: list[tuple] = []

    def fake_audio(video_path, workdir_path, force=False):
        calls.append(("audio", Path(workdir_path).name, force))
        return Path(workdir_path) / AUDIO_FILENAME

    def fake_transcribe(audio_path, workdir_path, cfg, force=False):
        calls.append(("transcribe", Path(audio_path).name, force))
        return Path(workdir_path) / TRANSCRIPT_FILENAME

    monkeypatch.setattr(cli, "extract_audio", fake_audio)
    monkeypatch.setattr(cli, "transcribe", fake_transcribe)

    result = cli.main(
        ["transcribe", "--config", str(config), "--force", str(video)]
    )

    assert result == 0
    assert calls == [
        ("audio", workdir.name, True),
        ("transcribe", AUDIO_FILENAME, True),
    ]


def test_select_requires_a_cached_transcript(tmp_path, monkeypatch, capsys):
    video = _make_video(tmp_path)
    config = _write_config(tmp_path)
    monkeypatch.setattr(cli, "_workdir_root", lambda: tmp_path / "work")

    result = cli.main(["select", "--config", str(config), str(video)])

    assert result == 1
    assert "Run 'clipper transcribe' first." in capsys.readouterr().err


def test_select_chunks_the_transcript_and_snaps_the_clips(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    config = _write_config(tmp_path)
    monkeypatch.setattr(cli, "_workdir_root", lambda: tmp_path / "work")
    workdir = workdir_for(video, tmp_path / "work")
    (workdir / TRANSCRIPT_FILENAME).write_text('{"segments": []}', encoding="utf-8")

    segments = [{"start": 0.0, "end": 1.0, "text": "hello"}]
    words = [{"word": "hello", "start": 0.0, "end": 1.0}]
    monkeypatch.setattr(cli, "_load_transcript", lambda path: (segments, words))
    monkeypatch.setattr(cli, "_video_properties", lambda path: (60.0, 100.0, 100.0, 30.0))
    monkeypatch.setattr(
        cli,
        "_selection_call_fn",
        lambda llm, video_path, workdir=None: lambda task, text: [
            {"start": 0.0, "end": 1.0, "content": "hello"}
        ],
    )

    seen: dict = {}

    def fake_select(
        segment_list,
        word_list,
        call_fn,
        duration,
        workdir_path,
        force=False,
        *,
        chunk_seconds=180.0,
    ):
        seen["segments"] = segment_list
        seen["words"] = word_list
        seen["duration"] = duration
        seen["force"] = force
        seen["chunk_seconds"] = chunk_seconds
        path = Path(workdir_path) / CLIPS_FILENAME
        path.write_text('[{"start": 0, "end": 1, "content": "hello"}]')
        return path

    snapped: list[tuple] = []

    def fake_snap(clips, word_list, workdir_path, force=False):
        snapped.append((clips, word_list, force))
        return Path(workdir_path) / CLIPS_SNAPPED_FILENAME

    monkeypatch.setattr(cli, "select_clips", fake_select)
    monkeypatch.setattr(cli, "snap_clips_file", fake_snap)

    result = cli.main(["select", "--config", str(config), str(video)])

    assert result == 0
    assert seen["segments"] == segments
    assert seen["words"] == words
    assert seen["duration"] == 60.0
    assert seen["chunk_seconds"] == 120.0
    assert snapped[0][0] == [{"start": 0, "end": 1, "content": "hello"}]
    assert snapped[0][1] == words


def test_select_reuses_cached_clips_without_an_api_key(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    config = _write_config(tmp_path)
    monkeypatch.setattr(cli, "_workdir_root", lambda: tmp_path / "work")
    workdir = workdir_for(video, tmp_path / "work")
    (workdir / TRANSCRIPT_FILENAME).write_text('{"segments": []}', encoding="utf-8")
    (workdir / CLIPS_FILENAME).write_text("[]", encoding="utf-8")
    (workdir / CLIPS_SNAPPED_FILENAME).write_text("[]", encoding="utf-8")
    monkeypatch.setattr(cli, "_video_properties", lambda path: (10.0, 100.0, 100.0, 30.0))

    def fail_if_called(llm, video_path, workdir=None):
        raise AssertionError("the LLM must not be built for a cached selection")

    monkeypatch.setattr(cli, "_selection_call_fn", fail_if_called)

    result = cli.main(["select", "--config", str(config), str(video)])

    assert result == 0


def test_render_requires_snapped_clips(tmp_path, monkeypatch, capsys):
    video = _make_video(tmp_path)
    config = _write_config(tmp_path)
    monkeypatch.setattr(cli, "_workdir_root", lambda: tmp_path / "work")
    monkeypatch.setattr(cli, "validate_startup", lambda cfg: {})
    workdir = workdir_for(video, tmp_path / "work")
    (workdir / TRANSCRIPT_FILENAME).write_text('{"segments": []}', encoding="utf-8")

    result = cli.main(
        ["render", "--config", str(config), "--out", str(tmp_path / "out"), str(video)]
    )

    assert result == 1
    assert "Run 'clipper select' first." in capsys.readouterr().err


def test_render_reuses_cached_clips_and_writes_the_summary(
    tmp_path, monkeypatch, capsys
):
    video = _make_video(tmp_path)
    config = _write_config(tmp_path)
    monkeypatch.setattr(cli, "_workdir_root", lambda: tmp_path / "work")
    monkeypatch.setattr(cli, "validate_startup", lambda cfg: {})
    workdir = workdir_for(video, tmp_path / "work")
    (workdir / TRANSCRIPT_FILENAME).write_text('{"segments": []}', encoding="utf-8")
    (workdir / CLIPS_SNAPPED_FILENAME).write_text("[]", encoding="utf-8")
    monkeypatch.setattr(cli, "_load_transcript", lambda path: ([], []))
    monkeypatch.setattr(cli, "_video_properties", lambda path: (10.0, 100.0, 100.0, 30.0))
    monkeypatch.setattr(cli, "render_is_cached", lambda *args: True)

    rendered: list[tuple] = []
    monkeypatch.setattr(cli, "_render_clips", lambda *args: rendered.append(args))

    summary = tmp_path / "out" / "clip" / "clips.csv"
    summary.parent.mkdir(parents=True)
    summary.write_text("")
    monkeypatch.setattr(cli, "write_summary", lambda *args: summary)

    result = cli.main(
        ["render", "--config", str(config), "--out", str(tmp_path / "out"), str(video)]
    )

    assert result == 0
    assert rendered == []
    output = capsys.readouterr().out
    assert "Reusing cached work: render." in output
    assert str(summary) in output
