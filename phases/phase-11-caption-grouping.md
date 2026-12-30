# Phase 11: Caption grouping

LangChain: not applicable (caption grouping only; no LLM call).

Files: grouping.py, tests/test_grouping.py.

Spec: group_words(words, cfg) -> list[Group] where a Group has words, start, end.
• Mode words: consecutive groups of words_per_group words.
• Mode seconds: window index = floor(word.start / seconds_per_group); one group per window that has words.
• If break_on_sentence_end is true, a group also ends right after a word whose text ends with ., ? or ! (plain string check, no NLP library). Strip trailing quotes/brackets before the check.
• Display time: group start = first word start; group end = next group's first-word start, or the last word's end for the final group.

Tests: both modes, sentence breaking on and off, display times, empty input.
