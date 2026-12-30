# Phase 28: Final sweep

LangChain: confirm no direct `openai` SDK imports/calls remain (only `langchain_openai`/`langchain_core` in the LLM layer) and that the optional LangSmith variables are documented.

Spec: run the full test suite; confirm the repo root contains only the allowed items (input/ output/ caption_config.json caption_config.reference.md .env.example start.bat start.command start.sh README.md plus build files Dockerfile Dockerfile.gpu docker-compose.yml docker-compose.gpu.yml pyproject.toml, plus src/ tests/ .workdir/); grep the code for hardcoded / or \\ in path strings, hardcoded keys or model names; do a clean-clone docker compose up --build on a multi-minute video; report results.
