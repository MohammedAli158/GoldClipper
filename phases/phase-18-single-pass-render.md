# Phase 18: Single-pass render

LangChain: not applicable (OpenCV/ffmpeg rendering only).

Files: render.py (part 1), tests/test_render_args.py.

Spec: render_clip(source, clip_start, clip_end, ass_path, crop_path, out_path, encoder).
• Read frames with OpenCV from the clip range (seek by frame index computed from fps; read exactly round((end-start)*fps) frames), crop with the path, resize to 1080x1920, write raw BGR frames to the stdin of ONE ffmpeg process.
• Same ffmpeg call: input 0 = raw video from pipe (state -f rawvideo -pix_fmt bgr24 -s 1080x1920 -r <fps>), input 1 = original file with -ss clip_start -to clip_end for audio. Map video from 0 and audio from 1. Apply the ass filter (with fontsdir) on the video stream.
• Output: H.264 libx264 -crf 18 -preset slow, AAC, yuv420p, -movflags +faststart.
• Filename: clip_001_<startsec>-<endsec>.mp4 in <output_dir>.
• Build the ffmpeg arg list in a separate pure function and unit-test it. Handle a broken pipe (ffmpeg died) by raising UserError with the stderr tail.
• Do not write any intermediate re-encoded file.

Done when: one clip renders, ffprobe shows 1080x1920, h264, aac, yuv420p, and captions are visible.
