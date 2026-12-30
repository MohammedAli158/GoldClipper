# Phase 23: CLI

LangChain: the CLI never imports an LLM SDK; it goes through the Phase 7 LangChain layer via the pipeline. Do not add a LangSmith-specific command or flag.

Files: cli.py, entry point in pyproject.toml, tests/test_cli.py.

Spec: use argparse. Commands: run (default when no command is given), transcribe, select, render, list-fonts. run [INPUT_VIDEO ...] --out --config --force plus caption overrides as flags that map 1:1 to config keys. No input files means every supported video in /data/input (or input/ outside Docker). Stage commands read from cache and fail with a clear UserError if the earlier stage output is missing. Catch UserError at the top, print the message, exit non-zero. No HTTP server.

Done when: clipper list-fonts, clipper run --help and a real clipper run on the test video all work.
