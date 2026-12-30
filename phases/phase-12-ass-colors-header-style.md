# Phase 12: ASS colors, header and style

LangChain: not applicable (ASS formatting only).

Files: ass.py (part 1), tests/test_ass_color.py.

Spec:
• hex_to_ass(hex) -> str: #RRGGBB -> &HBBGGRR& (byte order reversed). Example: #FF0000 -> &H0000FF&, #00FF00 -> &H00FF00&, #112233 -> &H332211&. Test these exact values.
• build_header(cfg, font_family) -> str: [Script Info] with PlayResX: 1080, PlayResY: 1920; [V4+ Styles] with one style from config (font, size, bold as -1/0, primary/outline/shadow colors, outline width, shadow depth, alignment from position, vertical margin); [Events] format line. Alignment: bottom=2, center=5, top=8 (ASS numpad).
• Note in README later: ASS has no stroke-weight setting; weight comes from bold and font choice.
