# Phase 20: Audio/video sync test

LangChain: not applicable (A/V sync measurement only).

Files: tests/test_sync.py (mark as slow).

Spec: generate a test source with a visible flash and an audible beep at the same known timestamp, render a clip that starts mid-video, then measure the offset between flash frame and beep in the output. Assert the offset is below one frame duration. Report the measured number.
