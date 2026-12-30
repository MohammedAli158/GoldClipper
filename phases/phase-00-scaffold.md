# Phase 0: Scaffold

LangChain: install `langchain-core`, `langchain-openai` and `langsmith`. Do not add the `langchain` meta-package if it pulls LangGraph; LangGraph is intentionally not used.

Goal: empty, installable package.

Create: pyproject.toml, src/clipper/__init__.py, empty modules each with a one-line docstring: prompts.py, config.py, errors.py, fonts_util.py, videos.py, audio.py, transcription.py, chunking.py, llm.py, selection.py, snapping.py, shifting.py, grouping.py, ass.py, face.py, render.py, summary.py, pipeline.py, cli.py. Create tests/, input/, output/, .gitkeep files, .gitignore (ignore .workdir/, .env, output/*, input/*).

Dependencies: langchain-core, langchain-openai, langsmith, whisperx, mediapipe, opencv-python-headless, numpy, scipy, fonttools, tqdm, pytest. Install them, then pin the versions pip actually resolved (pip freeze). Do not invent version numbers. `openai` is allowed only as a transitive dependency of `langchain-openai`, never imported directly.

Done when: pip install -e . works; python -c "import clipper" works; pytest runs with 0 tests and no errors.
