#!/usr/bin/env bash
# Start GoldClipper with Docker Compose (macOS: double-click this file).

cd "$(dirname "$0")" || {
    printf 'Could not change to the script directory.\n'
    exit 1
}

pause() {
    printf '\nPress any key to close...'
    IFS= read -r -n 1 _ || true
    printf '\n'
}

if ! docker info >/dev/null 2>&1; then
    printf 'Docker is not running. Open Docker Desktop and wait until it says it is running.\n'
    pause
    exit 1
fi

if [ ! -f .env ]; then
    printf '.env is missing.\n'
    printf 'Copy .env.example to .env, then paste your OpenAI API key and model name into .env.\n'
    pause
    exit 1
fi

openai_api_key=$(
    sed -n -E 's/^[[:space:]]*(export[[:space:]]+)?OPENAI_API_KEY[[:space:]]*=[[:space:]]*//p' .env \
        | tail -n 1 \
        | tr -d '\r' \
        | sed -E 's/[[:space:]]+$//'
)
openai_api_key=${openai_api_key%\"}
openai_api_key=${openai_api_key#\"}
openai_api_key=${openai_api_key%\'}
openai_api_key=${openai_api_key#\'}

if [ -z "$openai_api_key" ]; then
    printf 'OPENAI_API_KEY is empty in .env.\n'
    printf 'Copy .env.example to .env, then paste your OpenAI API key and model name into .env.\n'
    pause
    exit 1
fi

docker compose up --build
status=$?
pause
exit "$status"
