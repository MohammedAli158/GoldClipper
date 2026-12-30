"""Tests for the per-video LLM request/response trace log."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import clipper.pipeline as pipeline
from clipper.audio import AUDIO_FILENAME
from clipper.errors import UserError
from clipper.llm_trace import LLM_TRACE_FILENAME
from clipper.snapping import CLIPS_SNAPPED_FILENAME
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


def _install_stage_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_audio(video, workdir, force=False):
        path = Path(workdir) / AUDIO_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"audio")
        return path

    def fake_transcribe(audio, workdir, cfg, force=False):
        path = Path(workdir) / TRANSCRIPT_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
        return path

    def fake_candidates(llm, chunk_text, trace_metadata=None, sleep=None):
        return [{"start": 0.0, "end": 30.0}]

    def fake_ranking(llm, candidates_text, trace_metadata=None, sleep=None):
        return [{"id": 0, "score": 9}]

    def fake_snap(clips, words, workdir, force=False):
        path = Path(workdir) / CLIPS_SNAPPED_FILENAME
        path.write_text(json.dumps(clips), encoding="utf-8")
        return path

    def fake_render(source, start, end, ass_path, crop_path, out_path, encoder):
        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"mp4")
        return output

    monkeypatch.setattr(pipeline, "extract_audio", fake_audio)
    monkeypatch.setattr(pipeline, "transcribe", fake_transcribe)
    monkeypatch.setattr(pipeline, "call_candidates", fake_candidates)
    monkeypatch.setattr(pipeline, "call_ranking", fake_ranking)
    monkeypatch.setattr(pipeline, "snap_clips_file", fake_snap)
    monkeypatch.setattr(pipeline, "detect_face_track", lambda *args: [])
    monkeypatch.setattr(pipeline, "render_clip", fake_render)
    monkeypatch.setattr(
        pipeline,
        "_video_properties",
        lambda path: (60.0, 1920.0, 1080.0, 30.0),
    )


def _run(video: Path, tmp_path: Path, cfg: dict = CFG) -> Path:
    return pipeline.process_video(
        video,
        cfg,
        workdir_root=tmp_path / "work",
        out_root=tmp_path / "out",
        llm=object(),
    )


def _trace_path(video: Path, tmp_path: Path) -> Path:
    return workdir_for(video, tmp_path / "work") / LLM_TRACE_FILENAME


def test_process_video_writes_the_sent_transcript_and_the_answer(
    tmp_path, monkeypatch, capsys
):
    video = _make_video(tmp_path)
    _install_stage_mocks(monkeypatch)

    _run(video, tmp_path)

    path = _trace_path(video, tmp_path)
    assert path.is_file()
    text = path.read_text(encoding="utf-8")

    assert "## Candidate system prompt" in text
    assert "## Ranking system prompt" in text
    assert "## Chunk 0" in text
    assert "[0.00-29.50] hello world" in text
    assert "### Model response (candidate clips)" in text
    assert "## Ranking" in text
    assert "id 0: hello world" in text
    assert "### Model response (scores)" in text
    assert str(path) in capsys.readouterr().out


def test_a_second_run_does_not_touch_the_cached_trace(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    _install_stage_mocks(monkeypatch)

    _run(video, tmp_path)
    first = _trace_path(video, tmp_path).read_text(encoding="utf-8")

    _run(video, tmp_path)
    second = _trace_path(video, tmp_path).read_text(encoding="utf-8")

    assert second == first


def test_a_failed_call_is_logged_next_to_its_transcript(
    tmp_path, monkeypatch
):
    video = _make_video(tmp_path)
    _install_stage_mocks(monkeypatch)

    def failing_candidates(llm, chunk_text, trace_metadata=None, sleep=None):
        raise UserError("OpenAI model not found. Check OPENAI_MODEL in .env.")

    monkeypatch.setattr(pipeline, "call_candidates", failing_candidates)

    with pytest.raises(UserError, match="model not found"):
        _run(video, tmp_path)

    text = _trace_path(video, tmp_path).read_text(encoding="utf-8")
    assert "### Error" in text
    assert "OpenAI model not found" in text
    assert "[0.00-29.50] hello world" in text


def test_a_new_selection_overwrites_the_previous_trace(tmp_path, monkeypatch):
    video = _make_video(tmp_path)
    workdir = tmp_path / "work" / "some-id"
    seen: list[str] = []

    def fake_candidates(llm, chunk_text, trace_metadata=None, sleep=None):
        seen.append(chunk_text)
        return [{"start": 1.0, "end": 2.0}]

    monkeypatch.setattr(pipeline, "call_candidates", fake_candidates)

    first = pipeline._selection_call_fn(object(), video, workdir=workdir)
    first("candidates", "[0.00-1.00] first chunk")

    second = pipeline._selection_call_fn(object(), video, workdir=workdir)
    second("candidates", "[5.00-6.00] second chunk")

    text = (workdir / LLM_TRACE_FILENAME).read_text(encoding="utf-8")
    assert seen == ["[0.00-1.00] first chunk", "[5.00-6.00] second chunk"]
    assert "[5.00-6.00] second chunk" in text
    assert "first chunk" not in text
