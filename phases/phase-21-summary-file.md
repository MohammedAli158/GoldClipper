# Phase 21: Summary file

LangChain: not used; summary text comes from the Whisper words, not the LLM.

Files: summary.py, tests/test_summary.py.

Spec: write_summary(output_dir, clips, words) writes <output_dir>/clips.csv with columns number, start_sec, end_sec, text. The text is rebuilt from the Whisper words in range (not the LLM content). Use the csv module (handles commas and quotes), UTF-8 with BOM so Excel opens it correctly.
