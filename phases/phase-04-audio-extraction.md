# Phase 4: Audio extraction

LangChain: not applicable (ffmpeg audio extraction only).

Files: audio.py, tests/test_audio.py (small).

Spec: extract_audio(video_path, workdir, force) -> Path. Run ffmpeg via subprocess.run with an argument list (never shell=True): mono, 16 kHz, pcm_s16le WAV to <workdir>/audio.wav. Skip if cached. ffmpeg missing or non-zero exit -> UserError (with a disk-space hint if stderr contains 'No space left'). Never load the video into memory.

Done when: run on a short test video; ffprobe shows 1 channel, 16000 Hz, and duration within 0.1 s of the video.
