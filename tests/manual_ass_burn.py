"""Manual check: burn ASS captions onto a plain video (Phase 15).

Run from the repo root with ffmpeg on PATH::

    python tests/manual_ass_burn.py

The script builds a 5 s 1080x1920 test clip, renders one video for every
animation with both ``highlight_active_word`` settings, and prints the paths.
ffmpeg runs inside a throwaway work directory with relative filenames, so the
Windows ``ass`` filter path-escaping problem is avoided.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from clipper.ass import build_ass
from clipper.grouping import group_words

REPO_ROOT = Path(__file__).resolve().parents[1]
FONTS_DIR = REPO_ROOT / "src" / "clipper" / "fonts"
WORK_DIR = REPO_ROOT / ".workdir" / "phase15-ass-burn"

WIDTH = 1080
HEIGHT = 1920
FPS = 30
DURATION = 5

ANIMATIONS = ("none", "fade", "pop", "scale", "slide_up", "bounce")

WORDS = [
    {"word": "This", "start": 0.25, "end": 0.55},
    {"word": "is", "start": 0.55, "end": 0.80},
    {"word": "GoldClipper", "start": 0.80, "end": 1.35},
    {"word": "captions", "start": 1.45, "end": 2.00},
    {"word": "move", "start": 2.00, "end": 2.40},
    {"word": "word", "start": 2.40, "end": 2.80},
    {"word": "by", "start": 2.80, "end": 3.10},
    {"word": "word!", "start": 3.10, "end": 3.60},
    {"word": "Done", "start": 3.80, "end": 4.20},
    {"word": "at", "start": 4.20, "end": 4.40},
    {"word": "5s", "start": 4.40, "end": 4.70},
]

BASE_CONFIG = {
    "font_family": "Arimo",
    "font_size": 64,
    "bold": True,
    "text_color": "#FFFFFF",
    "highlight_color": "#FFD700",
    "outline_color": "#000000",
    "shadow_color": "#000000",
    "outline_width": 4,
    "shadow_depth": 2,
    "position": "bottom",
    "vertical_margin": 120,
    "uppercase": False,
    "animation": "none",
    "animation_duration_ms": 300,
    "grouping_mode": "words",
    "words_per_group": 3,
    "break_on_sentence_end": False,
}


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH.")
    return ffmpeg


def _run(command: list[str]) -> None:
    result = subprocess.run(
        command, cwd=WORK_DIR, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise SystemExit(
            f"Command failed ({result.returncode}): {' '.join(command)}\n"
            f"{result.stderr}"
        )


def _prepare_workspace() -> None:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    font_target = WORK_DIR / "fonts"
    font_target.mkdir()
    for font in sorted(FONTS_DIR.glob("*.ttf")):
        shutil.copy2(font, font_target / font.name)


def _build_base_video(ffmpeg: str) -> None:
    _run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x101820:s={WIDTH}x{HEIGHT}:r={FPS}:d={DURATION}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "base.mp4",
        ]
    )


def _burn(ffmpeg: str, ass_name: str, output_name: str, duration: float) -> None:
    _run(
        [
            ffmpeg,
            "-y",
            "-i",
            "base.mp4",
            "-vf",
            f"ass={ass_name}:fontsdir=fonts",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-t",
            str(duration),
            output_name,
        ]
    )


def main() -> None:
    ffmpeg = _require_ffmpeg()
    _prepare_workspace()
    _build_base_video(ffmpeg)

    groups = group_words(WORDS, BASE_CONFIG)
    outputs: list[Path] = []

    for animation in ANIMATIONS:
        for highlight in (False, True):
            config = {
                **BASE_CONFIG,
                "animation": animation,
                "highlight_active_word": highlight,
            }
            label = f"{animation}_{'highlight' if highlight else 'static'}"
            ass_name = f"{label}.ass"
            output_name = f"{label}.mp4"

            (WORK_DIR / ass_name).write_text(
                build_ass(groups, config, config["font_family"]), encoding="utf-8"
            )
            _burn(ffmpeg, ass_name, output_name, DURATION)
            outputs.append(WORK_DIR / output_name)

    print(f"Rendered {len(outputs)} videos in {WORK_DIR}")
    for output in outputs:
        print(f"  {output}")


if __name__ == "__main__":
    main()
