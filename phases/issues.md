# Issues in the original spec (fix before pasting)

• LLM stack change (resolved): use LangChain for every LLM call (`langchain-core` + `langchain-openai`, Pydantic structured output, LangChain runnables for prompting/retries) and optional LangSmith tracing. LangGraph is not used because the pipeline is a linear batch job; orchestration stays plain Python. Do not add the `langchain` meta-package if it pulls LangGraph; depend on `langchain-core`, `langchain-openai` and `langsmith` directly.
• Direct `openai` SDK usage (resolved): the original Phase 7 used `openai.chat.completions.create`. It is replaced by `langchain_openai.ChatOpenAI`; `openai` remains only as a transitive dependency of `langchain-openai`.

• Font list is a placeholder ([FONT NAMES: ALI WILL FILL THESE IN]). Phase 2 stops until you supply it.
• Root contents contradiction: it says root has 'exactly' the user-facing items, then also lists build files. Phase 28 uses the build-files-allowed reading. 
answer : Allow build-files make only this one exception 

• Duplicate requirement: clips.csv is specified twice (pipeline and UX). Merged into Phase 21.
Implement it only once 

• Animation per word: with one Dialogue per word, a naive implementation re-plays the animation on every word. Phase 14 applies it to the group's first event only. Confirm that is what you want.
make it configurable by user, naive approach or phase fourteen approach , support both 


• Highlight window end is not defined in the spec; Phase 13 uses next word start, last word until group end. yes and if its the last window, there will be no next window to get its end, at those time, keep that window as long as video ends 


• Snapping can invert a clip (end snaps before start). Spec is silent; Phase 9 drops such clips.

• Overlapping clips across chunks: the spec forbids dedupe, so overlaps are allowed. Intentional, but expect duplicates.

• A/V sync: frame-index seeking vs audio -ss can differ by under one frame. Phase 20 measures it.

• Windows local runs: the ffmpeg ass filter needs path escaping. Test inside Docker or WSL.
