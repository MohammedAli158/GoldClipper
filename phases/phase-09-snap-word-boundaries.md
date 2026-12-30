# Phase 9: Snap to word boundaries

LangChain: not applicable (word-boundary math only).

Files: snapping.py, tests/test_snapping.py.

Spec: snap_clips(clips, words) -> clips. words is the flat list of all words from transcript.json. Snap each clip's start to the start of the nearest word; snap end to the end of the nearest word. Ignore content. If after snapping end <= start, drop that clip and log it. Write result to <workdir>/clips_snapped.json.

Tests: hand-made words; clip starting mid-word; end mid-word; collapsed clip dropped.
