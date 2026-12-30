"""Cache, progress and error-handling tests for the pipeline."""

from __future__ import annotations

import errno
import json
from pathlib import Path

import pytest

import clipper.pipeline as pipeline
from clipper.errors import UserError
from clipper.audio import AUDIO_FILENAME
from clipper.transcription import TRANSCRIPT_FILENAME
from clipper.videos import workdir_for

CFG = {"font_family": "Arimo", "font_size": 64, "encoder": "libx264"}

TRANSCRIPT = {
    "segments": [
        {
            "start": 0.0,
            "end": 29.5,
            "text": "hello world",
            "words": [
                {"word": "hello", "start": 0.5, "end": 1.0},
                {"word": "world", "start": 29.0, "end": 29.5},
            ],
        }
    ]
}


def _make_video(tmp_path: Path, name: str = "clip.mp4") -> Path:
    video = tmp_path / name
    video.write_bytes(b"not a real video")
    return video


class _Recorder:
    def __init__(self) -> None:
        self.calls: dict[str, int] = {
            "audio": 0,
            "transcribe": 0,
            "llm": 0,
            "rank": 0,
            "snap": 0,
            "face": 0,
            "render": 0,
        }
        self.metadata: list[dict] = []


def _install_mocks(
    monkeypatch: pytest.MonkeyPatch, recorder: _Recorder, audio_error=None
) -> None:
    def fake_audio(video, workdir, force=False):
        recorder.calls["audio"] += 1
        if audio_error is not None:
            raise audio_error
        path = Path(workdir) / AUDIO_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"audio")
        return path

    def fake_transcribe(audio, workdir, cfg, force=False):
        recorder.calls["transcribe"] += 1
        path = Path(workdir) / TRANSCRIPT_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
        return path

    def fake_candidates(llm, chunk_text, trace_metadata=None, sleep=None):
        recorder.calls["llm"] += 1
        recorder.metadata.append(dict(trace_metadata or {}))
        return [{"start": 0.0, "end": 30.0}]

    def fake_ranking(llm, candidates_text, trace_metadata=None, sleep=None):
        recorder.calls["rank"] += 1
        recorder.metadata.append(dict(trace_metadata or {}))
        return [{"id": 0, "score": 9}]

    real_snap = pipeline.snap_clips_file

    def counting_snap(clips, words, workdir, force=False):
        recorder.calls["snap"] += 1
        return real_snap(clips, words, workdir, force)

    def fake_face(video, start, end):
        recorder.calls["face"] += 1
        return []

    def fake_render(source, start, end, ass_path, crop_path, out_path, encoder):
        recorder.calls["render"] += 1
        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"mp4")
        return output

    monkeypatch.setattr(pipeline, "extract_audio", fake_audio)
    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(pipeline, "call_candidates", fake_candidates)
    monkeypatch.setattr(pipeline, "call_ranking", fake_ranking)
    monkeypatch.setattr(pipeline, "snap_clips_file", counting_snap)
    monkeypatch.setattr(pipeline, "detect_face_track", fake_face)
    monkeypatch.setattr(pipeline, "render_clip", fake_render)
    monkeypatch.setattr(
        pipeline,
        "_video_properties",
        lambda path: (60.0, 1920.0, 1080.0, 30.0),
    )


def _run(video: Path, cfg: dict, tmp_path: Path, llm=None) -> Path:
    return pipeline.process_video(
        video,
        cfg,
        workdir_root=tmp_path / "work",
        out_root=tmp_path / "out",
        llm=object() if llm is None else llm,
    )


def test_caption_change_reuses_transcription_llm_and_snapping_but_rerenders(
    tmp_path, monkeypatch, capsys
):
    video = _make_video(tmp_path)
    recorder = _Recorder()
    _install_mocks(monkeypatch, recorder)

    first = _run(video, CFG, tmp_path)
    second = _run(video, {**CFG, "font_size": 48}, tmp_path)

    assert first == second == tmp_path / "out" / "clip" / "clips.csv"
    assert first.is_file()
    assert recorder.calls["transcribe"] == 1
    assert recorder.calls["llm"] == 1
    assert recorder.calls["rank"] == 1
    assert recorder.calls["snap"] == 1
    assert recorder.calls["render"] == 2
    assert recorder.calls["audio"] == 1
    assert recorder.calls["face"] == 1

    output = capsys.readouterr().out
    assert "Reusing cached work: transcription." in output
    assert "Reusing cached work: clip selection." in output
    assert "Reusing cached work: word-boundary snapping." in output


def test_unchanged_captions_reuse_the_rendered_clips(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    recorder = _Recorder()
    _install_mocks(monkeypatch, recorder)

    _run(video, CFG, tmp_path)
    _run(video, CFG, tmp_path)

    assert recorder.calls["render"] == 1


def test_selection_calls_get_video_metadata_and_chunk_index(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    recorder = _Recorder()
    _install_mocks(monkeypatch, recorder)

    _run(video, CFG, tmp_path)

    candidate_meta = recorder.metadata[0]
    assert candidate_meta["task"] == "candidates"
    assert candidate_meta["video_name"] == "clip.mp4"
    assert candidate_meta["video_id"] == pipeline.video_id(video)
    assert candidate_meta["chunk_index"] == 0

    rank_meta = recorder.metadata[1]
    assert rank_meta["task"] == "rank"
    assert rank_meta["rank_index"] == 0


def test_rendered_clip_uses_snapped_times(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    recorder = _Recorder()
    _install_mocks(monkeypatch, recorder)

    _run(video, CFG, tmp_path)

    clip = tmp_path / "out" / "clip" / "clip_001_0.5-29.5.mp4"
    assert clip.is_file()


def test_disk_full_oserror_becomes_one_plain_message(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    recorder = _Recorder()
    _install_mocks(
        monkeypatch,
        recorder,
        audio_error=OSError(errno.ENOSPC, "No space left on device"),
    )

    with pytest.raises(UserError) as excinfo:
        _run(video, CFG, tmp_path)

    assert str(excinfo.value) == pipeline.DISK_FULL_MESSAGE


def test_unknown_font_fails_before_any_stage_runs(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    recorder = _Recorder()
    _install_mocks(monkeypatch, recorder)

    with pytest.raises(UserError, match="Unknown font family") as excinfo:
        _run(video, {"font_family": "Nope"}, tmp_path)

    assert "Arimo" in str(excinfo.value)
    assert recorder.calls["audio"] == 0


def test_unexpected_error_is_logged_and_message_points_to_the_log(
    tmp_path, monkeypatch
):
    video = _make_video(tmp_path)
    recorder = _Recorder()
    _install_mocks(monkeypatch, recorder, audio_error=RuntimeError("boom"))

    with pytest.raises(UserError, match="See the log") as excinfo:
        _run(video, CFG, tmp_path)

    log_path = workdir_for(video, tmp_path / "work") / pipeline.LOG_FILENAME
    assert str(log_path) in str(excinfo.value)
    assert "boom" in log_path.read_text(encoding="utf-8")


def test_empty_folder_raises_the_no_videos_message(tmp_path):
    empty = tmp_path / "input"
    empty.mkdir()

    with pytest.raises(UserError, match="No videos found"):
        pipeline.process_videos(empty, CFG)


def test_explicit_unsupported_file_raises_the_unsupported_message(tmp_path):
    bad = tmp_path / "clip.flv"
    bad.write_bytes(b"x")

    with pytest.raises(UserError, match="Unsupported video type"):
        pipeline.process_videos(bad, CFG)


def test_startup_validation_runs_once_for_many_videos(tmp_path, monkeypatch):
    videos = [_make_video(tmp_path, "a.mp4"), _make_video(tmp_path, "b.mp4")]
    validated = []
    processed = []

    def fake_validate(cfg):
        validated.append(cfg)
        return {"Arimo": Path("Arimo.ttf")}

    def fake_process(video, cfg, force=False, **kwargs):
        processed.append(video)
        return tmp_path / "summary.csv"

    monkeypatch.setattr(pipeline, "validate_startup", fake_validate)
    monkeypatch.setattr(pipeline, "process_video", fake_process)

    pipeline.process_videos(videos, CFG)

    assert len(validated) == 1
    assert processed == videos
