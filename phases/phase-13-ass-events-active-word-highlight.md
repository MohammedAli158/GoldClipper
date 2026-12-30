# Phase 13: ASS events with active-word highlight

LangChain: not applicable (ASS event generation only).

Files: ass.py (part 2), tests/test_ass_events.py.

Spec: build_ass(groups, cfg, font_family) -> str.
• Time format H:MM:SS.cc (centiseconds).
• If highlight_active_word is false: one Dialogue per group.
• If true: one Dialogue per word inside the group, each showing the WHOLE group text with only the active word wrapped in the highlight color override and the others in text color. The active word's window runs from its start to the next word's start inside the group (last word: until group end). Do not use karaoke k tags.
• uppercase applies to the text. Escape characters that ASS treats specially (curly braces, backslashes, newlines).
• Text color override must be reset after the active word.

Tests: a 3-word group yields 3 events; each event contains all 3 words; only one is highlighted; windows are contiguous and cover the group display time.
