# Phase 19: Encoder selection

LangChain: not applicable (ffmpeg encoder probing only).

Files: render.py (part 2), tests/test_encoder.py.

Spec: choose_encoder(requested) -> (name, args). libx264 default. For nvenc, check that h264_nvenc is listed by ffmpeg -encoders and actually works (a 1-frame test encode); if not, print a warning and fall back to libx264. Wire into render_clip.

Tests: mocked subprocess for available, listed-but-fails, and not listed.
