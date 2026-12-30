"""Video discovery, working directory and cache helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .errors import UserError

SUPPORTED_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi")
RENDER_KEY_FILE = "render_key.txt"


def _supported_types() -> str:
    return ", ".join(SUPPORTED_EXTENSIONS)


def find_videos(input_dir: str | Path) -> list[Path]:
    """Return the supported video files in a folder (or a single explicit file)."""
    path = Path(input_dir)

    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise UserError(
                f"Unsupported video type: {path.name}. "
                f"Supported types: {_supported_types()}."
            )
        return [path]

    if not path.is_dir():
        raise UserError(f"Input folder not found: {path}")

    videos = sorted(
        item
        for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not videos:
        raise UserError(
            f"No videos found in the input folder: {path}. "
            f"Supported types: {_supported_types()}."
        )
    return videos


def video_id(path: str | Path) -> str:
    """Stable id from filename, size and mtime (never the file contents)."""
    video_path = Path(path)
    stat = video_path.stat()
    payload = f"{video_path.name}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def workdir_for(video_path: str | Path, workdir_root: str | Path) -> Path:
    """Return (and create) the working directory for a video."""
    workdir = Path(workdir_root) / video_id(video_path)
    workdir.mkdir(parents=True, exist_ok=True)
    return workdir


def output_dir_for(video_path: str | Path, out_root: str | Path) -> Path:
    """Return the output directory for a video."""
    return Path(out_root) / Path(video_path).stem


def stage_done(output_path: str | Path, force: bool = False) -> bool:
    """True when the stage output exists and a rerun was not forced."""
    return not force and Path(output_path).exists()


def render_key(caption_config_effective: dict, encoder: str) -> str:
    """Hash of the effective caption config and encoder, as canonical JSON."""
    payload = json.dumps(
        {"caption": caption_config_effective, "encoder": encoder},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_render_key(workdir: str | Path) -> str | None:
    """Read the stored render key for a workdir, if any."""
    marker = Path(workdir) / RENDER_KEY_FILE
    if not marker.is_file():
        return None
    return marker.read_text(encoding="utf-8").strip()


def write_render_key(workdir: str | Path, key: str) -> None:
    """Store the render key for a workdir."""
    workdir_path = Path(workdir)
    workdir_path.mkdir(parents=True, exist_ok=True)
    (workdir_path / RENDER_KEY_FILE).write_text(key, encoding="utf-8")


def render_is_cached(
    workdir: str | Path, key: str, output_paths: list[str | Path]
) -> bool:
    """True only when the stored key matches and every output exists."""
    if read_render_key(workdir) != key:
        return False
    return all(Path(output).exists() for output in output_paths)


def log_cached(stage_name: str) -> None:
    """Print a single clear line when a cached stage is reused."""
    print(f"Reusing cached work: {stage_name}.")
