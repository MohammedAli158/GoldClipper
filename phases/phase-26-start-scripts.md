# Phase 26: Start scripts

LangChain: LangSmith tracing is optional; never block startup when its variables are absent. Only OPENAI_API_KEY and OPENAI_MODEL are required.

Files: start.bat, start.command, start.sh.

Spec (each script):
1.  cd to its own directory first (double-click safe).
2.  Run docker info; if it fails, print a plain-English 'Docker is not running, open Docker Desktop and wait until it says running' message.
3.  If .env is missing or OPENAI_API_KEY is empty, print exactly what to do (copy .env.example to .env, paste key and model name) and stop.
4.  Run docker compose up --build.
5.  On any exit, success or error, wait for a key press before closing.

Make start.command and start.sh executable (note chmod +x and git file mode in NOTES.md). Windows .bat must use CRLF line endings.
