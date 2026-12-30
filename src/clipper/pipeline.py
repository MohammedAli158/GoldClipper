"""Pipeline orchestration, progress reporting and error handling.

``process_video`` runs one video through every stage: audio extraction,
transcription, chunking + LLM selection, word-boundary snapping, then one
render pass per clip (shift, group, ASS, face track, render) and finally the
summary CSV. ``process_videos`` validates the config and font once, then runs
each video with an overall tqdm percentage.

Caching uses the Phase 3 helpers: ``stage_done`` for file stages,
``render_key``/``render_is_cached`` for rendering and ``log_cached`` for the
"Reusing cached work" lines. LangChain metadata (video id/name and chunk index)
is attached by the selection callable, so LangSmith traces stay searchable
while tracing itself remains optional.
"""

from __future__ import annotations

import errno
import json
import sys
import traceback
from collections.abc import Iterable, Mapping
from itertools import count
from pathlib import Path
from typing import Any

import cv2
from tqdm import tqdm

from .ass import build_ass
from .audio import AUDIO_FILENAME, extract_audio
from .config import load_env, require_api_settings, validate_config
from .errors import UserError
from .face import build_crop_path, detect_face_track
from .fonts_util import FONTS_DIR, build_font_map, validate_font
from .grouping import group_words
from .llm import build_llm, call_candidates, call_ranking
from .llm_trace import LLM_TRACE_FILENAME, LlmTrace
from .render import DEFAULT_ENCODER, clip_output_path, render_clip
from .selection import CLIPS_FILENAME, select_clips
from .shifting import CLIPS_DIRNAME, clip_words_filename, shift_clip_words_file
from .snapping import CLIPS_SNAPPED_FILENAME, snap_clips_file
from .summary import write_summary
from .transcription import TRANSCRIPT_FILENAME, transcribe
from .videos import (
    find_videos,
    log_cached,
    output_dir_for,
    render_is_cached,
    render_key,
    stage_done,
    video_id,
    workdir_for,
    write_render_key,
)

DEFAULT_WORKDIR_ROOT = Path(".workdir")
DEFAULT_OUTPUT_ROOT = Path("output")
DEFAULT_CHUNK_MINUTES = 2.0
DEFAULT_CROP_SMOOTHING = 0.5
MAX_PAN_PX_PER_SEC = 120.0
LOG_FILENAME = "pipeline.log"
FACE_FILENAME = "clip_{index:03d}_face.json"
CAPTION_FILENAME = "clip_{index:03d}.ass"
DISK_FULL_MESSAGE = "The disk is full. Free up space and try again."

NON_RENDER_KEYS = frozenset(
    {
        "chunk_minutes",
        "whisper_model",
        "language",
        "initial_prompt",
        "compute_type",
        "batch_size",
        "encoder",
    }
)


def validate_startup(config: Mapping) -> dict[str, Path]:
    """Validate the config and font family once, before any heavy work."""
    plain = dict(config)
    validate_config(plain)
    font_map = build_font_map(FONTS_DIR)
    validate_font(plain, font_map)
    return font_map


def effective_caption_config(config: Mapping) -> dict[str, Any]:
    """Return the config subset that changes the rendered captions.

    Transcription, chunking and encoder settings are excluded; the encoder is
    hashed separately by ``render_key``. ``crop_smoothing`` stays because it
    changes the rendered frames.
    """
    return {
        key: value
        for key, value in config.items()
        if key not in NON_RENDER_KEYS
    }


def _report(video_name: str, stage: str) -> None:
    """Print one progress line naming the video and the stage."""
    print(f"{video_name}: {stage}", flush=True)


def _read_json(path: str | Path) -> Any:
    """Read a JSON stage output, turning read failures into UserError."""
    output_path = Path(path)
    try:
        return json.loads(output_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise UserError(
            f"Missing stage output: {output_path}. Run the earlier stage first."
        ) from None
    except json.JSONDecodeError as exc:
        raise UserError(
            f"Stage output is not valid JSON: {output_path} ({exc})"
        ) from None


def _load_transcript(path: str | Path) -> tuple[list[dict], list[dict]]:
    """Return the transcript segments and the flat word list."""
    payload = _read_json(path)
    segments = payload.get("segments", []) if isinstance(payload, Mapping) else []

    words: list[dict] = []
    for segment in segments:
        if not isinstance(segment, Mapping):
            continue
        for word in segment.get("words", []) or []:
            words.append(word)
    return list(segments), words


def _video_properties(
    video_path: str | Path,
) -> tuple[float, float, float, float]:
    """Return (duration, width, height, fps) for a video."""
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise UserError(f"Could not open video: {Path(video_path).name}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)
        height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)
    finally:
        capture.release()

    if (
        not (fps > 0)
        or not (frame_count > 0)
        or not (width > 0)
        or not (height > 0)
    ):
        raise UserError(
            f"Could not read the size or duration of {Path(video_path).name}."
        )
    return frame_count / fps, width, height, fps


def _build_llm_trace(llm: Any, video_path: Path, workdir: Path | None):
    """Create the per-video LLM trace file, or None when no workdir is given."""
    if workdir is None:
        return None
    settings = load_env()
    model = getattr(llm, "model_name", None) or settings["OPENAI_MODEL"]
    base_url = (
        getattr(llm, "openai_api_base", None) or settings["OPENAI_BASE_URL"]
    )
    path = Path(workdir) / LLM_TRACE_FILENAME
    trace = LlmTrace(
        path,
        video_name=video_path.name,
        model=str(model or "unknown"),
        base_url=str(base_url or "(OpenAI default)"),
    )
    print(f"LLM trace: {path}", flush=True)
    return trace


def _selection_call_fn(
    llm: Any, video_path: str | Path, workdir: str | Path | None = None
):
    """Wrap the two LLM selection calls with per-video LangSmith metadata.

    ``call_fn(task, text)`` handles ``task == "candidates"`` (one call per
    transcript chunk) and ``task == "rank"`` (one global ranking call). When
    ``workdir`` is given, every request and answer is also appended to
    ``<workdir>/llm_trace.md`` (see ``clipper.llm_trace``).
    """
    if llm is None:
        llm = build_llm(require_api_settings())

    video_path = Path(video_path)
    identity = {"video_id": video_id(video_path), "video_name": video_path.name}
    chunk_counter = count()
    rank_counter = count()
    trace = None
    if workdir is not None:
        trace = _build_llm_trace(llm, video_path, Path(workdir))

    def call_fn(task: str, text: str) -> list[dict]:
        if task not in ("candidates", "rank"):
            raise UserError(f"Unknown selection task: {task}")
        metadata = dict(identity)
        metadata["task"] = task
        if task == "candidates":
            index = next(chunk_counter)
            metadata["chunk_index"] = index
        else:
            index = next(rank_counter)
            metadata["rank_index"] = index
        try:
            if task == "candidates":
                response = call_candidates(llm, text, trace_metadata=metadata)
            else:
                response = call_ranking(llm, text, trace_metadata=metadata)
        except Exception as exc:
            if trace is not None:
                trace.record_error(task, index, text, exc)
            raise
        if trace is not None:
            if task == "candidates":
                trace.record_candidates(index, text, response)
            else:
                trace.record_ranking(text, response)
        return response

    return call_fn


def _face_track(
    video_path: str | Path,
    start: float,
    end: float,
    clips_dir: str | Path,
    index: int,
    force: bool,
) -> list[tuple[float, float | None]]:
    """Return cached face samples for one clip, detecting them only if needed."""
    path = Path(clips_dir) / FACE_FILENAME.format(index=index)

    if stage_done(path, force):
        payload = _read_json(path)
        if isinstance(payload, Mapping):
            cached_start = payload.get("start")
            cached_end = payload.get("end")
            if (
                isinstance(cached_start, (int, float))
                and isinstance(cached_end, (int, float))
                and abs(float(cached_start) - start) <= 1e-6
                and abs(float(cached_end) - end) <= 1e-6
            ):
                log_cached("face detection")
                samples: list[tuple[float, float | None]] = []
                for sample in payload.get("track", []) or []:
                    if not isinstance(sample, (list, tuple)) or len(sample) != 2:
                        continue
                    time_value, center = sample
                    samples.append(
                        (
                            float(time_value),
                            None if center is None else float(center),
                        )
                    )
                return samples

    track = detect_face_track(video_path, start, end)
    payload = {
        "start": start,
        "end": end,
        "track": [[time_value, center] for time_value, center in track],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError as exc:
        raise UserError(f"Could not write face track: {exc}") from None
    return track


def _render_clips(
    video_path: Path,
    video_name: str,
    workdir: Path,
    output_dir: Path,
    clips: list[dict],
    words: list[dict],
    cfg: Mapping,
    src_w: float,
    src_h: float,
    fps: float,
    force: bool,
) -> None:
    """Run shift, group, ASS, face and render for every snapped clip."""
    shift_clip_words_file(clips, words, workdir, force=force)
    clips_dir = workdir / CLIPS_DIRNAME
    total = len(clips)
    encoder = cfg.get("encoder", DEFAULT_ENCODER)
    smoothing = float(cfg.get("crop_smoothing", DEFAULT_CROP_SMOOTHING))

    for index, clip in enumerate(clips, start=1):
        start = float(clip["start"])
        end = float(clip["end"])
        _report(video_name, f"Rendering clip {index} of {total}")

        shifted_path = clips_dir / clip_words_filename(index)
        shifted_words = _read_json(shifted_path)
        groups = group_words(shifted_words, cfg)
        ass_text = build_ass(
            groups, cfg, str(cfg.get("font_family", "")), duration=end - start
        )
        ass_path = clips_dir / CAPTION_FILENAME.format(index=index)
        clips_dir.mkdir(parents=True, exist_ok=True)
        try:
            ass_path.write_text(ass_text, encoding="utf-8", newline="\n")
        except OSError as exc:
            raise UserError(f"Could not write captions: {exc}") from None

        track = _face_track(video_path, start, end, clips_dir, index, force)
        crop_path = build_crop_path(
            track,
            src_w,
            src_h,
            fps,
            end - start,
            smoothing,
            MAX_PAN_PX_PER_SEC,
        )

        out_path = clip_output_path(output_dir, index, start, end)
        render_clip(video_path, start, end, ass_path, crop_path, out_path, encoder)


def _is_disk_full(exc: BaseException) -> bool:
    """True for an ENOSPC error or an ffmpeg "no space" message."""
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return True
    text = str(exc).lower()
    return (
        "no space left" in text
        or "enospc" in text
        or "disk quota exceeded" in text
    )


def _write_log(log_path: Path, video_path: Path, exc: BaseException) -> None:
    """Append an unexpected error traceback to the per-video log file."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"--- {video_path.name} ---\n")
            traceback.print_exception(
                type(exc), exc, exc.__traceback__, file=handle
            )
            handle.write("\n")
    except OSError:
        pass


def process_video(
    video: str | Path,
    cfg: Mapping,
    force: bool = False,
    *,
    workdir_root: str | Path | None = None,
    out_root: str | Path | None = None,
    llm: Any = None,
    font_map: dict[str, Path] | None = None,
) -> Path:
    """Process one video end to end and return the summary CSV path.

    Config and font validation happen first (unless ``font_map`` was already
    validated by ``process_videos``). Each stage reuses its cached output and
    prints ``Reusing cached work: <stage>``; rendering is reused only when the
    render key and every clip output still match. Expected problems become one
    plain-English ``UserError``; unexpected ones are logged to the workdir.
    """
    video_path = Path(video)
    if font_map is None:
        font_map = validate_startup(cfg)

    workdir = workdir_for(
        video_path, DEFAULT_WORKDIR_ROOT if workdir_root is None else workdir_root
    )
    output_dir = output_dir_for(
        video_path, DEFAULT_OUTPUT_ROOT if out_root is None else out_root
    )
    log_path = workdir / LOG_FILENAME
    video_name = video_path.name

    try:
        audio_path = workdir / AUDIO_FILENAME
        if stage_done(audio_path, force):
            log_cached("audio")
        else:
            _report(video_name, "Extracting audio")
            extract_audio(video_path, workdir, force=force)

        transcript_path = workdir / TRANSCRIPT_FILENAME
        if stage_done(transcript_path, force):
            log_cached("transcription")
        else:
            _report(video_name, "Transcribing")
            transcribe(audio_path, workdir, cfg, force=force)
        segments, words = _load_transcript(transcript_path)

        duration, src_w, src_h, fps = _video_properties(video_path)

        clips_path = workdir / CLIPS_FILENAME
        if stage_done(clips_path, force):
            log_cached("clip selection")
        else:
            _report(video_name, "Choosing clips")
            call_fn = _selection_call_fn(llm, video_path, workdir=workdir)
            chunk_seconds = (
                float(cfg.get("chunk_minutes", DEFAULT_CHUNK_MINUTES)) * 60.0
            )
            select_clips(
                segments,
                words,
                call_fn,
                duration,
                workdir,
                force=force,
                chunk_seconds=chunk_seconds,
            )
        clips = _read_json(clips_path)

        snapped_path = workdir / CLIPS_SNAPPED_FILENAME
        if stage_done(snapped_path, force):
            log_cached("word-boundary snapping")
        else:
            _report(video_name, "Snapping to word boundaries")
            snap_clips_file(clips, words, workdir, force=force)
        snapped = _read_json(snapped_path)

        encoder = cfg.get("encoder", DEFAULT_ENCODER)
        key = render_key(effective_caption_config(cfg), encoder)
        output_paths = [
            clip_output_path(
                output_dir, index, float(clip["start"]), float(clip["end"])
            )
            for index, clip in enumerate(snapped, start=1)
        ]

        if not force and render_is_cached(workdir, key, output_paths):
            log_cached("render")
        else:
            _render_clips(
                video_path,
                video_name,
                workdir,
                output_dir,
                snapped,
                words,
                cfg,
                src_w,
                src_h,
                fps,
                force,
            )
            write_render_key(workdir, key)

        _report(video_name, "Writing summary")
        return write_summary(output_dir, snapped, words)
    except Exception as exc:
        if _is_disk_full(exc):
            raise UserError(DISK_FULL_MESSAGE) from exc
        if isinstance(exc, UserError):
            raise
        _write_log(log_path, video_path, exc)
        raise UserError(
            f"Unexpected error while processing {video_name}. "
            f"See the log for details: {log_path}"
        ) from exc


def process_videos(
    videos: str | Path | Iterable[str | Path],
    cfg: Mapping,
    force: bool = False,
    *,
    workdir_root: str | Path | None = None,
    out_root: str | Path | None = None,
    llm: Any = None,
) -> list[Path]:
    """Process a folder, one file or a list of videos with one tqdm bar.

    Config and font validation run once here, before any video is touched, so
    a bad config fails fast. ``find_videos`` supplies the "no videos" and
    "unsupported file" messages when a path is passed instead of a list.
    """
    if isinstance(videos, (str, Path)):
        video_list = find_videos(videos)
    else:
        video_list = list(videos)

    if not video_list:
        raise UserError("No videos found to process.")

    font_map = validate_startup(cfg)

    results: list[Path] = []
    progress = tqdm(video_list, desc="Overall", unit="video", file=sys.stderr)
    for video in progress:
        progress.set_postfix_str(Path(video).name)
        results.append(
            process_video(
                video,
                cfg,
                force,
                workdir_root=workdir_root,
                out_root=out_root,
                llm=llm,
                font_map=font_map,
            )
        )
    return results
