# Phase 6: Chunking

LangChain: not applicable (pure text chunking; no LLM call).

Files: chunking.py, tests/test_chunking.py.

Spec: chunk_transcript(segments, chunk_minutes) -> list[str]. Split only at segment boundaries (never mid-segment), no overlap. Each chunk is lines of [123.40] segment text where the number is the ABSOLUTE segment start in seconds with 2 decimals (never reset per chunk). A new chunk starts when a segment's start is >= chunk_start + chunk_minutes*60. Handle empty input and a single huge segment.

Tests: absolute times preserved; no segment appears twice or is lost; boundary behavior.
