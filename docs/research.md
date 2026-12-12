# Design and research

## The goal

Memory layers such as Mem0, Zep and Letta call an LLM on every write to
extract, merge and summarise memories. That costs a model call per message,
stores a paraphrase instead of what was said, and decides what matters before
anyone knows the question. NoMem's goal is the same job with **no generative
model anywhere**: rules, hashes, classical IR and, optionally, a small
embedding model.

The design in one line: **store verbatim, index richly, decide at read
time.**

## Principles

- **Verbatim storage.** Every memory is something that was said, with its
  date. Annotations (entities, dates, slot facts, importance) sit beside the
  text and never replace it.
- **Decide at read time.** Ranking happens when a question arrives, so
  nothing is thrown away on a guess.
- **Surface conflicts, don't resolve them.** When a fact changes, both
  versions are shown with dates and the agent's own model decides.
- **A hard budget and a full log.** The context always fits, and every
  inclusion or drop is explained.
- **Extractive only.** Compaction quotes sentences; it never paraphrases.
  There is no `LLMCompactor`, and there won't be one.

## Results

Measured 2026-12-12 (LoCoMo NoMem rows) and 2026-11-30 (LongMemEval, Mem0) at
a 1,000-token context; full tables and method in [Benchmarks](benchmarks.md)
and [Latency, footprint and cost](performance.md).

| | LoCoMo | LongMemEval |
| --- | --- | --- |
| Answer accuracy (gpt-4o-mini J), NoMem search, packed | **75.4** | **76.0** |
| Answer accuracy, NoMem `build_context()` | 74.9 | 74.2 |
| Answer accuracy, Mem0 OSS (`infer=True`, LLM extraction), packed | 69.4 | not run |
| Answer accuracy, Mem0 OSS (`infer=False`, no LLM), packed | 60.9 | 70.4 |
| Search recall@5 (LoCoMo turns, LME sessions) | 63.8% | 93.4% |
| Context recall, `build_context()` | 77.1% | 83.6% |

Retrieval rows use Model2Vec (main after 0.4.0, 2026-12-02); rules only gives
61.5 / 89.8 and 73.9 / 78.2. Answer accuracy with 95% intervals is in
[NoMem vs Mem0](comparison.md#answer-accuracy-with-confidence-intervals).
The LLM is in the benchmark only. On one LoCoMo conversation, `add` takes
2.7 ms and `build_context()` 8.8 ms (p50, on disk), against 6.5 ms and
18.3 ms for Mem0 without its LLM and 1.4 s per `add` with it.

## What the measurements taught us

Every change is followed by `python benchmarks/run_all.py`. The full step
log, with ablations, is
[`benchmarks/TRAJECTORY.md`](https://github.com/saswattulo/NoMem/blob/main/benchmarks/TRAJECTORY.md).
The decisions that mattered:

| Change | Effect | Kept? |
| --- | --- | --- |
| Entity ranker, ignoring entities in more than 2% of turns | Unfiltered it cost 11 R@5 points on LoCoMo | Yes, with the cap |
| Model2Vec vectors under rank fusion | Weight 1.0 hurt; 0.15 gave +1.8 R@5 | Superseded by score fusion |
| Score fusion instead of RRF, plus a long-turn penalty | LongMemEval turn R@5 55.9 to 78.5; LoCoMo 58.6 to 62.3 | Yes |
| Assistant cue ("what you recommended") | Single-session-assistant R@5 82.1 to 89.3 | Yes |
| Passage indexing of long turns | Hurt user-fact questions, at most +1 of 56 elsewhere | No |
| Extractive summary slice | Slightly lower context recall on LoCoMo | Opt-in only |
| Flexible archival slice (`archival_max_ratio`) | LongMemEval context recall +6 points | Yes |

Contradiction rules were tuned on one set and measured once on a fresh
held-out set written beforehand: 21 of 30 updates caught (14 before the
latest round of rules), 0 of 30 false flags, and 3 pairs flagged in 5,882
real LoCoMo turns.

## Known gaps

- `build_context()` keeps recent turns in the budget, which helps a live
  agent but trails packed search by 1.4 points of answer accuracy on LoCoMo
  and 1.8 on LongMemEval. Recent turns carry no date.
- Preference and multi-session questions need evidence spread over turns
  that share few words with the question.
- Contradiction rules miss numbers written as words, ordinals and some brand
  names.
- The annotators are English-only.

## Roadmap

- **Done:** token-budgeted core, hybrid LLM-free retrieval, slot facts,
  contradictions, HTTP API, MCP server, framework adapters, `forget()`.
- **Next:** a tool-output isolation helper and a demo notebook.
- **Later:** optional encoders as extras (GLiNER entities with a
  co-occurrence graph, cross-encoder reranking) and pattern packs for other
  languages.
