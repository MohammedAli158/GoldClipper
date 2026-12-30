"""Append-only Markdown log of every clip-selection LLM request and answer.

The pipeline writes one ``llm_trace.md`` per video inside its workdir. It
records both prompts once, then every transcript chunk sent for candidate
extraction and the global ranking request, with the model's response, so a
run can be audited (or debugged) without re-running selection. Logging is
best-effort: a trace that cannot be written never fails the run.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .prompts import CANDIDATE_SYSTEM_PROMPT, RANK_SYSTEM_PROMPT

LLM_TRACE_FILENAME = "llm_trace.md"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class LlmTrace:
    """Write each request/response pair to a Markdown file as it happens."""

    def __init__(
        self,
        path: str | Path,
        *,
        video_name: str = "",
        model: str = "",
        base_url: str = "",
    ) -> None:
        self.path = Path(path)
        self._enabled = True
        header = (
            "# LLM clip-selection trace\n\n"
            f"- Video: `{video_name}`\n"
            f"- Model: `{model}`\n"
            f"- Base URL: `{base_url}`\n"
            f"- Started: {_now()}\n\n"
            "## Candidate system prompt\n\n"
            f"````text\n{CANDIDATE_SYSTEM_PROMPT}\n````\n\n"
            "## Ranking system prompt\n\n"
            f"````text\n{RANK_SYSTEM_PROMPT}\n````\n"
        )
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(header, encoding="utf-8")
        except OSError:
            self._enabled = False

    def _append(self, entry: str) -> None:
        if not self._enabled:
            return
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(entry)
                handle.flush()
        except OSError:
            self._enabled = False

    @staticmethod
    def _payload(response: Any) -> str:
        if isinstance(response, (dict, list)):
            return json.dumps(response, ensure_ascii=False, indent=2)
        return str(response)

    def record_candidates(
        self, chunk_index: int, chunk_text: str, response: Any
    ) -> None:
        """Append one successful candidate-extraction call."""
        body = chunk_text.rstrip("\n")
        entry = (
            f"\n---\n\n## Chunk {chunk_index}\n\n"
            f"Sent: {_now()}\n\n"
            f"### Transcript sent to the LLM\n\n"
            f"````text\n{body}\n````\n\n"
            f"### Model response (candidate clips)\n\n"
            f"````json\n{self._payload(response)}\n````\n"
        )
        self._append(entry)

    def record_ranking(self, candidates_text: str, response: Any) -> None:
        """Append the successful global ranking call."""
        body = candidates_text.rstrip("\n")
        entry = (
            f"\n---\n\n## Ranking\n\n"
            f"Sent: {_now()}\n\n"
            f"### Candidates sent to the LLM\n\n"
            f"````text\n{body}\n````\n\n"
            f"### Model response (scores)\n\n"
            f"````json\n{self._payload(response)}\n````\n"
        )
        self._append(entry)

    def record_error(
        self,
        task: str,
        index: int,
        text: str,
        exc: BaseException,
    ) -> None:
        """Append one failed call so the reason is visible next to the input."""
        body = text.rstrip("\n")
        label = "Chunk" if task == "candidates" else "Ranking"
        heading = "Transcript" if task == "candidates" else "Candidates"
        number = f" {index}" if task == "candidates" else ""
        entry = (
            f"\n---\n\n## {label}{number}\n\n"
            f"Sent: {_now()}\n\n"
            f"### {heading} sent to the LLM\n\n"
            f"````text\n{body}\n````\n\n"
            f"### Error\n\n"
            f"````text\n{type(exc).__name__}: {exc}\n````\n"
        )
        self._append(entry)
