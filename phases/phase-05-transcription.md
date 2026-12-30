# Phase 5: Transcription

LangChain: not used. Transcription is local WhisperX; never send audio to an LLM.

Files: transcription.py, tests/test_interpolate.py.

Spec:
• interpolate_missing_times(words) -> words: PURE function, write and test it first. A word missing start or end gets times interpolated from neighbors (evenly between the previous word's end and the next word's start; handle first/last word and runs of several missing words). Never drop a word.
• transcribe(audio_path, workdir, cfg, force) -> Path runs WhisperX locally: load model (whisper_model, auto device cuda/cpu, compute_type, batch_size), transcribe, then word-level alignment. Pass language and initial_prompt from config.
• Output <workdir>/transcript.json: {"segments": [{"start": f, "end": f, "text": s, "words": [{"word": s, "start": f, "end": f}]}]}. Times are float seconds of the original video.
• Before the first model download print: First run: downloading speech models, this can take several minutes.
• Never send audio to any LLM.

Tests: interpolation cases (single gap, run of gaps, gap at start, gap at end).

Done when: transcript.json for a short video exists; every word has numeric start and end, and start <= end. Print the first 5 words as proof.
