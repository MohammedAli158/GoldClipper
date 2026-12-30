# Phase 17: Crop path and smoothing

LangChain: not applicable (numeric crop smoothing only).

Files: face.py (part 2), tests/test_crop_path.py.

Spec: pure function build_crop_path(track, src_w, src_h, fps, duration, smoothing, max_pan_px_per_sec) -> per-frame crop x.
• Crop width = src_h * 9 / 16 (full source height). Crop x = face center minus half crop width, clamped to [0, src_w - crop_w].
• Hold the last known position over gaps; if no face was ever seen, center crop.
• Smooth with an exponential moving average (strength from crop_smoothing), then limit movement per frame to max_pan_px_per_sec / fps.
• Output one x per output frame.

Tests: center fallback; gap holding; clamping at both edges; max pan speed never exceeded; a jump in face position produces a glide, not a snap.
