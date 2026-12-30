# Phase 10: Timestamp shift (critical)

LangChain: not applicable (timestamp math only).

Files: shifting.py, tests/test_shifting.py.

Spec: shift_words(words, clip_start, clip_end) -> list[dict]:
1.  Select every word with word.start >= clip_start and word.end <= clip_end.
2.  Shift: new_start = word.start - clip_start, new_end = word.end - clip_start.
3.  Assert every new time is >= 0 and <= clip_end - clip_start. Use a tiny epsilon (1e-6) for float noise. Violation raises AssertionError with a clear message.
4.  A wrapper writes <workdir>/clips/clip_XXX_words.json (XXX zero-padded to 3, 1-based).

Tests (hand-made transcript): words fully inside kept; word straddling start or end excluded; shifted times exact; first word of clip starts at >= 0; an injected bad word triggers the assertion.
