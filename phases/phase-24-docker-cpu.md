# Phase 24: Docker (CPU)

LangChain: `.env.example` also lists the optional LangSmith variables (LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT, LANGSMITH_ENDPOINT) as empty/example placeholders. They are never required for a run.

Files: Dockerfile, docker-compose.yml, .env.example, .dockerignore.

Spec: slim Python base with ffmpeg and libass installed; install the package; non-root user with UID/GID from build args or env (default 1000); default command clipper run. Compose mounts ./input:/data/input, ./output:/data/output, ./.workdir:/data/workdir, a named volume for model caches (set the HuggingFace and torch cache env vars to it), env_file: .env. .env.example has placeholders OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL, LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT and LANGSMITH_ENDPOINT (all empty or example text, no real values).

Done when: docker compose up --build processes a video end to end; output files are not root-owned on Linux; second run reuses the model volume.
