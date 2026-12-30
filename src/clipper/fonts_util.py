"""Font discovery and selection helpers."""

from __future__ import annotations

from pathlib import Path

from fontTools.ttLib import TTFont

from .errors import UserError

FONT_SUFFIXES = (".ttf", ".otf")
FONTS_DIR = Path(__file__).resolve().parent / "fonts"


def _family_name(path: Path) -> str:
    """Read the family name (name table ID 1) from a font file."""
    try:
        with TTFont(path) as font:
            name = font["name"].getDebugName(1)
    except Exception as exc:
        raise UserError(f"Could not read font file: {path} ({exc})") from None

    if not name:
        raise UserError(f"Font file has no family name (name table ID 1): {path}")
    return name


def _face_priority(path: Path) -> int:
    """Prefer the Regular face when several files share one family."""
    stem = path.stem.lower()
    if "regular" in stem and "italic" not in stem:
        return 0
    if "italic" not in stem:
        return 1
    return 2


def build_font_map(fonts_dir: str | Path) -> dict[str, Path]:
    """Map each font family found in fonts_dir to its preferred font file."""
    directory = Path(fonts_dir)
    if not directory.is_dir():
        raise UserError(f"Fonts folder not found: {directory}")

    font_map: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in FONT_SUFFIXES:
            continue
        family = _family_name(path)
        current = font_map.get(family)
        if current is None or _face_priority(path) < _face_priority(current):
            font_map[family] = path
    return font_map


def list_fonts() -> list[str]:
    """Return the family names available in the bundled fonts folder."""
    return sorted(build_font_map(FONTS_DIR))


def validate_font(config: dict, font_map: dict[str, Path]) -> None:
    """Raise UserError if the configured font family is not available."""
    family = config.get("font_family")
    if family in font_map:
        return

    valid = ", ".join(sorted(font_map)) or "(none found)"
    raise UserError(
        f"Unknown font family: {family!r}. Valid families: {valid}."
    )
