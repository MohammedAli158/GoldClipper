# Phase 3: Video discovery, identity, workdir, cache helpers

LangChain: not applicable (filesystem and cache only).

Files: videos.py, tests/test_videos.py.

Spec:
• find_videos(input_dir): returns supported files (.mp4 .mov .mkv .webm .avi, case-insensitive). No videos -> UserError('No videos found in the input folder...'). A file with an unsupported extension that was passed explicitly -> UserError naming the file and the supported types.
• video_id(path) = first 16 hex chars of sha256 of filename|size|mtime_ns. Never hash file contents (files are several GB).
• workdir_for(video_path, workdir_root) -> <workdir_root>/<video_id>/ (created). output_dir_for(video_path, out_root) -> <out_root>/<video_name>/.
• Generic helper stage_done(output_path, force) -> bool: True if the output exists and force is False.
• Render cache key: render_key(caption_config_effective, encoder) -> str (sha256 of canonical JSON, sorted keys). Helpers to read and write a marker file <workdir>/render_key.txt. Render is skipped only if key matches AND the outputs exist.
• A function log_cached(stage_name) that prints one clear line like Reusing cached work: transcription.

Tests: same file same id; changing size or mtime changes id; render_key changes when any caption option or encoder changes and stays equal when only key order changes.
