# Phase 7: Prompt file and LangChain LLM call with retries

LangChain: this is the LLM phase. Use `langchain-openai.ChatOpenAI` plus LangChain runnables and Pydantic structured output. Never import or call the `openai` SDK directly. LangSmith tracing is optional and must be driven only by environment variables.

Files: prompts.py, llm.py, tests/test_llm_retry.py.

Spec:
• prompts.py holds one constant SYSTEM_PROMPT. Content: you are a short-form video editor; you receive a timestamped transcript chunk; choose moments that work as standalone YouTube Shorts / Instagram Reels (self-contained, strong hook, complete thought, no dangling context); use the absolute timestamps given; each clip starts at the beginning of a thought and ends at the end of one; there are NO duration or count limits; return ONLY JSON of shape {"clips": [{"start": 123.4, "end": 171.0, "content": "..."}]}.
• Define Pydantic models `Clip(start: float, end: float, content: str)` and `ClipList(clips: list[Clip])` in llm.py. Inspect the installed Pydantic/LangChain APIs before coding; do not guess signatures.
• build_llm(settings: dict) -> ChatOpenAI using `model=OPENAI_MODEL`, `api_key=OPENAI_API_KEY`, `base_url=OPENAI_BASE_URL or None`, `temperature=0`, and `max_retries=0` (retries are handled here so the backoff is exact).
• call_llm(llm, chunk_text, trace_metadata: dict | None = None, sleep=time.sleep) -> list[dict]: build a ChatPromptTemplate from SYSTEM_PROMPT plus the chunk text, pipe it into `llm.with_structured_output(ClipList)` (or a LangChain JSON output parser if the configured endpoint does not support structured output), and invoke with `config={"run_name": "clip-selection", "metadata": trace_metadata or {}}` so LangSmith records the video id and chunk index. Return `[clip.model_dump() for clip in parsed.clips]`.
• Retry up to 5 times on: LangChain/API error, unparseable JSON, or schema-invalid output (missing clips, not a list, items not dicts with start/end/content keys). Backoff 1, 2, 4, 8, 16 seconds. Log every retry. Fallback parse: strip markdown fences before json.loads if a text parser is used. After the last retry fails raise UserError.
• Auth failure or model-not-found must raise a UserError telling the user to check .env (do not retry those 5 times). Detect them from the LangChain/OpenAI exception type or HTTP status; do not match on fragile message text alone.
• LangSmith: do not hardcode keys, projects or endpoints. Tracing turns on automatically when LANGSMITH_TRACING=true (or legacy LANGCHAIN_TRACING_V2=true) and LANGSMITH_API_KEY (or LANGCHAIN_API_KEY) is set. Never make tracing a requirement.
• Sleep must be injectable (parameter sleep=time.sleep) so tests do not wait.

Tests (fake LangChain runnable, no network): success first try; fails twice then succeeds (check backoff values 1 then 2); fenced JSON parsed when a text parser is used; schema-invalid retried; 5 retries exhausted raises; auth error not retried; trace metadata is passed to invoke.
