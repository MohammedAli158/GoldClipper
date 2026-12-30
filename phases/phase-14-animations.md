# Phase 14: Animations

LangChain: not applicable (ASS animation tags only).

Files: ass.py (part 3), tests/test_ass_anim.py.

Spec: animation_tags(name, duration_ms, cfg) -> str returns override tags prepended to the group's FIRST event only (decision: later per-word events of the same group must not re-trigger the animation; log in NOTES.md).
• none: empty.
• fade: fad(duration, 0).
• pop: t transform with fscx/fscy that overshoots slightly (e.g. 100 -> ~115 -> 100).
• scale: grows from ~70% to 100% via t with fscx/fscy.
• slide_up: move from slightly below the final position to it.
• bounce: chained t transforms.
• All use animation_duration_ms. Use the real ASS tag syntax; check the libass tag spec before writing if unsure.

Tests: each name returns the expected tag substring; none returns empty; unknown name raises.
