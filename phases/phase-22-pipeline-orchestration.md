# Phase 22: Pipeline orchestration, progress, error handling

LangChain: the LLM stage is the Phase 7 LangChain runnable. Pass per-video metadata (video id/name, chunk index) through `call_llm` so LangSmith traces are searchable. LangSmith is optional; the pipeline must run normally without it. No LangGraph: orchestration stays plain Python.

Files: pipeline.py, tests/test_pipeline_cache.py.

Spec: process_video(video, cfg, force) runs: audio -> transcribe -> chunk -> select -> snap -> per clip (shift, group, ass, face, render) -> summary.
• Cache per stage via Phase 3 helpers; print Reusing cached work: <stage> whenever skipped.
• Editing only caption options changes render_key: transcription, LLM and snapping are reused, render reruns. Prove this with a test using mocked stages (count calls).
• Progress lines: video name, stage name (Extracting audio, Transcribing, Choosing clips, Rendering clip 3 of 12), and an overall percentage (tqdm).
• Catch and convert to one plain-English line: missing/invalid API key or wrong model, no videos, unsupported file, out of disk space (OSError errno ENOSPC or ffmpeg stderr), unknown font (lists valid ones). Anything else unexpected may show a short message plus log file path.
• Validate config and font once at startup, before any heavy work.
• Never prompt the user interactively.
