# Phase 15: Verify captions by burning onto a plain video

LangChain: not applicable (ffmpeg burn and visual verification only).

Files: a throwaway script tests/manual_ass_burn.py (not shipped in the user-facing root).

Spec: generate a plain 1080x1920 test video with ffmpeg (color or testsrc source, 5 s), build an .ass from a hand-made word list, burn with the ass filter and fontsdir=src/clipper/fonts, output an mp4. Each animation and both highlight settings should be tried.

Windows warning: the ass filter path needs escaping (drive-letter colons, backslashes). Run this in Docker or WSL/Linux, or copy the files into the ffmpeg working directory and use relative names.

Done when: you open the video and confirm the font renders as configured, the highlight moves word by word, and timing is right. Report what you saw. Do not proceed if fonts fall back to a default.
