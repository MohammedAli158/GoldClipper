# Phase 1: Errors and config validation

LangChain: expose LangSmith settings through `load_env()` so the CLI/docs can report tracing status. Tracing is optional and must never be required to run.

Files: errors.py, config.py, caption_config.json, tests/test_config.py.

Spec:
• errors.py: one class UserError(Exception) carrying a plain-English message. Expected problems raise this; the CLI later prints only the message, no stack trace.
• caption_config.json (valid JSON, no comments) with these keys and sensible defaults: font_family, font_size, bold, text_color, highlight_color, outline_color, shadow_color, outline_width, shadow_depth, highlight_active_word, uppercase, position (bottom|center|top), vertical_margin, animation (none|fade|pop|scale|slide_up|bounce), animation_duration_ms, grouping_mode (words|seconds), words_per_group (default 3), seconds_per_group (default 2.0), break_on_sentence_end (default true).
• Also pipeline settings in the same file under their own keys: chunk_minutes (12), whisper_model (small), language (en), initial_prompt (the Hinglish sample), compute_type, batch_size, crop_smoothing, encoder (libx264|nvenc).
• load_config(path, overrides: dict) -> dict: load, apply overrides, validate, return effective config. Validate: unknown keys, unknown animation, invalid hex (must match #RRGGBB), words_per_group < 1, seconds_per_group <= 0, bad position, bad grouping_mode, non-bool for bool fields. Every failure raises UserError naming the key, the bad value and the allowed values.
• Do NOT validate the font here (done in Phase 2).
• load_env() returns OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL plus the optional LangSmith settings LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT and LANGSMITH_ENDPOINT (falling back to the legacy LANGCHAIN_TRACING_V2, LANGCHAIN_API_KEY, LANGCHAIN_PROJECT and LANGCHAIN_ENDPOINT names). A separate function require_api_settings() raises UserError if key or model is empty; LangSmith settings are never required. Nothing hardcoded.

Tests: valid default config loads; each bad value above raises UserError.

Done when: pytest tests/test_config.py passes.
