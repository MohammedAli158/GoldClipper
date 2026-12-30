"""Audio extraction helpers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .errors import UserError

AUDIO_FILENAME = "audio.wav"
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_FORMAT = "pcm_s16le"


def extract_audio(
    video_path: str | Path, workdir: str | Path, force: bool = False
) -> Path:
    """Extract mono 16 kHz 16-bit PCM WAV audio from a video.

    The existing audio file is reused unless ``force`` is set.
    """
    video = Path(video_path)
    audio_path = Path(workdir) / AUDIO_FILENAME

    if audio_path.exists() and not force:
        return audio_path

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise UserError(
            "ffmpeg not found on PATH. Install ffmpeg and run the pipeline again."
        )

    audio_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(video),
        "-vn",
        "-ac",
        str(CHANNELS),
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        SAMPLE_FORMAT,
        str(audio_path),
    ]

    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except OSError as exc:
        raise UserError(f"Could not run ffmpeg: {exc}") from None

    if result.returncode != 0:
        audio_path.unlink(missing_ok=True)
        stderr = result.stderr or ""
        message = (
            f"ffmpeg failed to extract audio from {video.name} "
            f"(exit code {result.returncode})."
        )
        if "No space left" in stderr:
            message += " The disk is full; free up space and try again."
        raise UserError(message)

    return audio_path
