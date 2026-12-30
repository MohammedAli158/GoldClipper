# Phase 27: Documentation

LangChain: document that the LLM layer is LangChain (`langchain-core` + `langchain-openai`, Pydantic structured output), that LangSmith tracing is optional via LANGSMITH_TRACING / LANGSMITH_API_KEY / LANGSMITH_PROJECT (legacy LANGCHAIN_* aliases also work), and that LangGraph is intentionally not used because the pipeline is linear.

Files: README.md, caption_config.reference.md.

README must contain: step-by-step quickstart for Windows, macOS, Linux (including Docker Desktop install); WSL2/virtualization note and a troubleshooting entry; keep the repo out of OneDrive-synced folders; config table for every caption option; the Hinglish initial_prompt tuning note; the ASS stroke-weight note; GPU instructions; troubleshooting for Docker not running, WSL2, OneDrive mounts, disk space, invalid API key, unknown font; any ambiguity decisions from NOTES.md.

reference.md: every config option with type, allowed values, default, one-line effect.
