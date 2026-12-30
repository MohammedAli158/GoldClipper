"""Command-line interface for the clipper pipeline.

The CLI is a thin argparse wrapper around the pipeline stages. It never imports
an LLM SDK itself: clip selection goes through the Phase 7 LangChain layer via
the pipeline. ``run`` is the default command when none is given.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .audio import AUDIO_FILENAME, extract_audio
from .config import load_config
from .errors import UserError
from .fonts_util import list_fonts
from .pipeline import (
    DEFAULT_CHUNK_MINUTES,
    _load_transcript,
    _read_json,
    _render_clips,
    _selection_call_fn,
    _video_properties,
    effective_caption_config,
    process_videos,
    validate_startup,
)
from .render import DEFAULT_ENCODER, clip_output_path
from .selection import CLIPS_FILENAME, select_clips
from .snapping import CLIPS_SNAPPED_FILENAME, snap_clips_file
from .summary import write_summary
from .transcription import TRANSCRIPT_FILENAME, transcribe
from .videos import (
    find_videos,
    log_cached,
    output_dir_for,
    render_is_cached,
    render_key,
    workdir_for,
    write_render_key,
)

DEFAULT_CONFIG_PATH = "caption_config.json"
DOCKER_DATA_ROOT = Path("/data")
COMMANDS = ("run", "transcribe", "select", "render", "list-fonts")
HELP_FLAGS = ("-h", "--help")

CONFIG_OVERRIDE_TYPES: dict[str, type] = {
    "font_family": str,
    "font_size": int,
    "bold": bool,
    "text_color": str,
    "highlight_color": str,
    "outline_color": str,
    "shadow_color": str,
    "outline_width": int,
    "shadow_depth": int,
    "highlight_active_word": bool,
    "uppercase": bool,
    "position": str,
    "vertical_margin": int,
    "animation": str,
    "animation_duration_ms": int,
    "animation_per_word": bool,
    "grouping_mode": str,
    "words_per_group": int,
    "seconds_per_group": float,
    "break_on_sentence_end": bool,
    "chunk_minutes": float,
    "whisper_model": str,
    "language": str,
    "initial_prompt": str,
    "compute_type": str,
    "batch_size": int,
    "crop_smoothing": float,
    "encoder": str,
}


def _default_input_dir() -> Path:
    """Return ``/data/input`` inside Docker, otherwise ``input/``."""
    data_input = DOCKER_DATA_ROOT / "input"
    return data_input if DOCKER_DATA_ROOT.is_dir() else Path("input")


def _default_output_root() -> Path:
    """Return ``/data/output`` inside Docker, otherwise ``output/``."""
    data_output = DOCKER_DATA_ROOT / "output"
    return data_output if DOCKER_DATA_ROOT.is_dir() else Path("output")


def _workdir_root() -> Path:
    """Return ``/data/workdir`` inside Docker, otherwise ``.workdir/``."""
    data_workdir = DOCKER_DATA_ROOT / "workdir"
    return data_workdir if DOCKER_DATA_ROOT.is_dir() else Path(".workdir")


def _output_root(args: argparse.Namespace) -> Path:
    """Return the ``--out`` value or the platform default output root."""
    out = getattr(args, "out", None)
    return Path(out) if out else _default_output_root()


def _config_overrides(args: argparse.Namespace) -> dict:
    """Collect the caption/config flags that were actually supplied."""
    overrides: dict = {}
    for key in CONFIG_OVERRIDE_TYPES:
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    return overrides


def _resolve_videos(args: argparse.Namespace) -> list[Path]:
    """Expand the input arguments (or the default input folder) to video files."""
    inputs = list(args.videos) if args.videos else [_default_input_dir()]
    videos: list[Path] = []
    for item in inputs:
        videos.extend(find_videos(item))
    return videos


def _lazy_selection_call_fn(video: str | Path, workdir: str | Path | None = None):
    """Build the LLM callable only when it is actually invoked.

    This keeps ``clipper select`` working from a cached ``clips.json`` without
    requiring ``OPENAI_API_KEY``. When ``workdir`` is given the requests and
    answers are logged to ``<workdir>/llm_trace.md``.
    """
    holder: dict = {}

    def call_fn(task: str, text: str) -> list[dict]:
        if "fn" not in holder:
            holder["fn"] = _selection_call_fn(None, video, workdir=workdir)
        return holder["fn"](task, text)

    return call_fn


def _require_stage(path: str | Path, command: str) -> Path:
    """Return an existing stage output or raise a clear UserError."""
    stage_path = Path(path)
    if not stage_path.is_file():
        raise UserError(
            f"Missing required file: {stage_path}. Run 'clipper {command}' first."
        )
    return stage_path


def _add_common_arguments(parser: argparse.ArgumentParser, *, out: bool) -> None:
    """Add the input, config, force (and optional output) arguments."""
    parser.add_argument(
        "videos",
        nargs="*",
        metavar="INPUT_VIDEO",
        help="Video files or folders to process (default: the input folder).",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to the JSON config file (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute stages even when cached output already exists.",
    )
    if out:
        parser.add_argument(
            "--out",
            default=None,
            help="Output folder for rendered clips and the summary CSV.",
        )


def _add_override_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose every config key as a flag that maps 1:1 to that key."""
    for key, value_type in CONFIG_OVERRIDE_TYPES.items():
        flag = "--" + key.replace("_", "-")
        if value_type is bool:
            parser.add_argument(
                flag,
                dest=key,
                action=argparse.BooleanOptionalAction,
                default=None,
                help=f"Override config '{key}'.",
            )
        else:
            parser.add_argument(
                flag,
                dest=key,
                type=value_type,
                default=None,
                help=f"Override config '{key}'.",
            )


def _build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="clipper",
        description="Turn long videos into short vertical clips with captions.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run", help="Process videos end to end (the default command)."
    )
    _add_common_arguments(run, out=True)
    _add_override_arguments(run)

    transcribe_parser = subparsers.add_parser(
        "transcribe", help="Extract audio and write transcript.json."
    )
    _add_common_arguments(transcribe_parser, out=False)

    select_parser = subparsers.add_parser(
        "select", help="Select clips with the LLM and snap them to words."
    )
    _add_common_arguments(select_parser, out=False)

    render_parser = subparsers.add_parser(
        "render", help="Render the snapped clips and write the summary CSV."
    )
    _add_common_arguments(render_parser, out=True)

    subparsers.add_parser("list-fonts", help="List the bundled font families.")

    return parser


def _normalise_argv(argv: Sequence[str] | None) -> list[str]:
    """Insert the default ``run`` command when none (or only flags) is given."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and (args[0] in COMMANDS or args[0] in HELP_FLAGS):
        return args
    return ["run", *args]


def _command_run(args: argparse.Namespace) -> int:
    """Process every selected video end to end."""
    config = load_config(args.config, _config_overrides(args))
    videos = _resolve_videos(args)
    process_videos(
        videos,
        config,
        args.force,
        workdir_root=_workdir_root(),
        out_root=_output_root(args),
    )
    return 0


def _command_transcribe(args: argparse.Namespace) -> int:
    """Extract audio and transcribe every selected video."""
    config = load_config(args.config)
    for video in _resolve_videos(args):
        workdir = workdir_for(video, _workdir_root())
        print(f"{video.name}: Extracting audio", flush=True)
        audio_path = extract_audio(video, workdir, force=args.force)
        print(f"{video.name}: Transcribing", flush=True)
        transcribe(audio_path, workdir, config, force=args.force)
    return 0


def _command_select(args: argparse.Namespace) -> int:
    """Select clips from the cached transcript and snap them to word boundaries."""
    config = load_config(args.config)
    for video in _resolve_videos(args):
        workdir = workdir_for(video, _workdir_root())
        transcript_path = _require_stage(
            workdir / TRANSCRIPT_FILENAME, "transcribe"
        )
        segments, words = _load_transcript(transcript_path)
        duration, _, _, _ = _video_properties(video)

        chunk_seconds = (
            float(config.get("chunk_minutes", DEFAULT_CHUNK_MINUTES)) * 60.0
        )
        call_fn = _lazy_selection_call_fn(video, workdir)
        clips_path = select_clips(
            segments,
            words,
            call_fn,
            duration,
            workdir,
            force=args.force,
            chunk_seconds=chunk_seconds,
        )
        clips = _read_json(clips_path)
        snap_clips_file(clips, words, workdir, force=args.force)
    return 0


def _command_render(args: argparse.Namespace) -> int:
    """Render the cached snapped clips and write each video's summary CSV."""
    config = load_config(args.config)
    validate_startup(config)

    for video in _resolve_videos(args):
        workdir = workdir_for(video, _workdir_root())
        transcript_path = _require_stage(
            workdir / TRANSCRIPT_FILENAME, "transcribe"
        )
        snapped_path = _require_stage(
            workdir / CLIPS_SNAPPED_FILENAME, "select"
        )
        _, words = _load_transcript(transcript_path)
        snapped = _read_json(snapped_path)
        _, src_w, src_h, fps = _video_properties(video)
        output_dir = output_dir_for(video, _output_root(args))

        encoder = config.get("encoder", DEFAULT_ENCODER)
        key = render_key(effective_caption_config(config), encoder)
        output_paths = [
            clip_output_path(
                output_dir, index, float(clip["start"]), float(clip["end"])
            )
            for index, clip in enumerate(snapped, start=1)
        ]

        if not args.force and render_is_cached(workdir, key, output_paths):
            log_cached("render")
        else:
            _render_clips(
                video,
                video.name,
                workdir,
                output_dir,
                snapped,
                words,
                config,
                src_w,
                src_h,
                fps,
                args.force,
            )
            write_render_key(workdir, key)

        summary_path = write_summary(output_dir, snapped, words)
        print(summary_path)
    return 0


def _command_list_fonts(args: argparse.Namespace) -> int:
    """Print the bundled font family names, one per line."""
    for family in list_fonts():
        print(family)
    return 0


HANDLERS = {
    "run": _command_run,
    "transcribe": _command_transcribe,
    "select": _command_select,
    "render": _command_render,
    "list-fonts": _command_list_fonts,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI, turning expected problems into a message and exit code 1."""
    parser = _build_parser()
    args = parser.parse_args(_normalise_argv(argv))
    try:
        return HANDLERS[args.command](args)
    except UserError as exc:
        print(exc.message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
