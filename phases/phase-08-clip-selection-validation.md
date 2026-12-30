# Phase 8: Clip selection and validation

LangChain: `call_fn` is the Phase 7 LangChain-backed callable; never call an LLM SDK directly from selection.py. Validation stays plain Python.

Files: selection.py, tests/test_selection.py.

Spec:
• validate_clips(items, video_duration) -> list[dict]: each item needs numeric start and end with start < end; clamp both into [0, video_duration]; discard items that are invalid after clamping. NO duration filter, no count filter, no dedupe.
• select_clips(chunks, call_fn, video_duration, workdir, force) -> Path: process chunks sequentially, one request each, validate each result, append to one flat list, write <workdir>/clips.json as [{start, end, content}]. Skip if cached.
• If the final list is empty, write [] and print a plain-English notice (not an exception).

Tests: clamping, discarding, strings-as-numbers rejected, ordering preserved.
