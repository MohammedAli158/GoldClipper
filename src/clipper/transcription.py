"""Local speech transcription with WhisperX."""

from __future__ import annotations

import gc
import json
import math
import numbers
from pathlib import Path

from .errors import UserError

TRANSCRIPT_FILENAME = "transcript.json"
FIRST_RUN_MESSAGE = (
    "First run: downloading speech models, this can take several minutes."
)


def _valid_time(value: object) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _fill_run(
    words: list[dict],
    start: int,
    stop: int,
    prev_end: float | None,
    next_start: float | None,
) -> None:
    count = stop - start
    left = prev_end if prev_end is not None else 0.0
    right = next_start if next_start is not None else left
    if right < left:
        right = left
    step = (right - left) / count

    for offset, index in enumerate(range(start, stop)):
        word_start = left + offset * step
        word_end = left + (offset + 1) * step
        word = words[index]
        if not _valid_time(word.get("start")):
            word["start"] = word_start
        if not _valid_time(word.get("end")):
            word["end"] = word_end
        if word["start"] > word["end"]:
            word["end"] = word["start"]


def interpolate_missing_times(words: list[dict]) -> list[dict]:
    """Return words with missing start/end times filled from their neighbours.

    Consecutive words with a missing time are spread evenly between the previous
    word's end and the next word's start. A leading gap starts at 0; a trailing
    gap collapses to the previous word's end. Words are never dropped and the
    input list is not modified.
    """
    result = [dict(word) for word in words]
    index = 0

    while index < len(result):
        if _valid_time(result[index].get("start")) and _valid_time(
            result[index].get("end")
        ):
            index += 1
            continue

        run_start = index
        while index < len(result) and not (
            _valid_time(result[index].get("start"))
            and _valid_time(result[index].get("end"))
        ):
            index += 1
        run_stop = index

        prev_end = None
        for previous in range(run_start - 1, -1, -1):
            if _valid_time(result[previous].get("end")):
                prev_end = float(result[previous]["end"])
                break

        next_start = None
        for following in range(run_stop, len(result)):
            if _valid_time(result[following].get("start")):
                next_start = float(result[following]["start"])
                break

        _fill_run(result, run_start, run_stop, prev_end, next_start)

    return result


def _normalise_word(word: dict) -> dict:
    start = float(word["start"]) if _valid_time(word.get("start")) else 0.0
    end = float(word["end"]) if _valid_time(word.get("end")) else start
    start = max(0.0, start)
    end = max(start, end)
    return {"word": str(word.get("word", "")), "start": start, "end": end}


def _seconds(value: object, fallback: float) -> float:
    return max(0.0, float(value)) if _valid_time(value) else fallback


def _whisperx():
    import whisperx

    return whisperx


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def transcribe(
    audio_path: str | Path,
    workdir: str | Path,
    cfg: dict,
    force: bool = False,
) -> Path:
    """Transcribe an audio file locally and write word-level ``transcript.json``."""
    audio = Path(audio_path)
    workdir_path = Path(workdir)
    transcript_path = workdir_path / TRANSCRIPT_FILENAME

    if transcript_path.exists() and not force:
        return transcript_path

    if not audio.exists():
        raise UserError(f"Audio file not found: {audio}")

    first_run = not transcript_path.exists()
    if first_run:
        print(FIRST_RUN_MESSAGE)

    model_name = str(cfg.get("whisper_model", "small"))
    compute_type = str(cfg.get("compute_type", "default"))
    batch_size = int(cfg.get("batch_size", 16))
    language = cfg.get("language") or None
    initial_prompt = cfg.get("initial_prompt") or None

    try:
        whisperx = _whisperx()
        device = "cuda" if _cuda_available() else "cpu"

        asr_options = None
        if initial_prompt is not None:
            asr_options = {"initial_prompt": initial_prompt}

        model = whisperx.load_model(
            model_name,
            device,
            compute_type=compute_type,
            language=language,
            asr_options=asr_options,
        )
        audio_data = whisperx.load_audio(str(audio))
        result = model.transcribe(
            audio_data, batch_size=batch_size, language=language
        )
        del model
        gc.collect()
        if device == "cuda":
            import torch

            torch.cuda.empty_cache()

        segments = result.get("segments", [])
        if segments:
            align_language = language or result.get("language") or "en"
            align_model, align_metadata = whisperx.load_align_model(
                align_language, device
            )
            aligned = whisperx.align(
                segments,
                align_model,
                align_metadata,
                audio_data,
                device,
                print_progress=False,
            )
            aligned_segments = aligned.get("segments", [])
        else:
            aligned_segments = []
    except Exception as exc:
        raise UserError(f"Transcription failed: {exc}") from None

    flat_words: list[dict] = []
    for segment in aligned_segments:
        for word in segment.get("words", []):
            flat_words.append(
                {
                    "word": word.get("word", ""),
                    "start": word.get("start"),
                    "end": word.get("end"),
                }
            )

    flat_words = [
        _normalise_word(word)
        for word in interpolate_missing_times(flat_words)
    ]

    output_segments = []
    cursor = 0
    for segment in aligned_segments:
        count = len(segment.get("words", []))
        words = flat_words[cursor : cursor + count]
        cursor += count

        start = _seconds(segment.get("start"), words[0]["start"] if words else 0.0)
        end = _seconds(
            segment.get("end"), words[-1]["end"] if words else start
        )
        end = max(start, end)
        output_segments.append(
            {
                "start": start,
                "end": end,
                "text": str(segment.get("text", "")),
                "words": words,
            }
        )

    payload = {"segments": output_segments}
    workdir_path.mkdir(parents=True, exist_ok=True)
    temporary_path = transcript_path.with_suffix(".json.tmp")
    try:
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary_path.replace(transcript_path)
    except OSError as exc:
        temporary_path.unlink(missing_ok=True)
        raise UserError(f"Could not write transcript: {exc}") from None

    return transcript_path
