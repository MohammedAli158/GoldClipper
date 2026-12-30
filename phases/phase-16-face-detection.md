# Phase 16: Face detection

LangChain: not applicable (OpenCV/MediaPipe only).

Files: face.py (part 1), tests/test_face.py.

Spec: detect_face_track(video_path, start, end, fps_sample=5) -> list[(t, center_x_px | None)]. Use OpenCV to read ONLY the clip time range, sample about 5 frames per second (never load the video into memory), run MediaPipe face detection on each sampled frame, take the largest face if several, return its horizontal center in source pixels, None when no face. Check the installed MediaPipe API before coding. Release the capture in a finally.

Done when: on a short clip with a face you print the first 10 samples.
