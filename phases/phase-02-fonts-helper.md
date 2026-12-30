# Phase 2: Fonts helper

LangChain: not applicable (font handling only).

Files: fonts_util.py, src/clipper/fonts/README.md, tests/test_fonts.py.

Spec:
• Fonts live in src/clipper/fonts/. You (the human) must supply the font list and files first. If the folder has no fonts, the agent must stop and ask, not download or invent fonts. Only OFL/Apache fonts, each with its license file.
• build_font_map(fonts_dir) -> dict[family_name, Path] reads the family name from each .ttf/.otf with fontTools (name table ID 1). Note the choice in NOTES.md.
• validate_font(config, font_map): if font_family is not in the map, raise UserError listing every valid family name.
• list-fonts logic as a function list_fonts() -> list[str] (CLI wiring comes later).
• fonts/README.md lists each font's family name and license.

Done when: a script prints the family map from the real fonts folder; test for the unknown-font error message passes.
