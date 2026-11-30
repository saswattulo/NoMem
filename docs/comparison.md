# NoMem vs Mem0

Measured on 2026-11-28 with Mem0 OSS (`mem0ai` 2.2.1) on 4 CPUs, using
`benchmarks/mem0_bench.py`: the same data, questions, evidence labels and
metrics as NoMem's own LoCoMo and LongMemEval benchmarks. The full write-up,
with every table, is
[`benchmarks/MEM0_COMPARISON.md`](https://github.com/saswattulo/NoMem/blob/main/benchmarks/MEM0_COMPARISON.md).

## Summary

--8<-- "docs/_comparison_table.md"

## How it was measured

Mem0 normally calls an LLM on every write to rewrite turns into facts. With
`infer=False` it stores each turn verbatim and skips the LLM, so both
systems hold exactly the same text, and Mem0 still uses its own hybrid
search (cosine over Qdrant plus BM25 over spaCy-lemmatised text). Both are
given the same embedding model in each row.

Context recall is measured by packing each system's search results,
best-first, into 1,000 tokens. NoMem's own `build_context()` also keeps
recent turns in the budget, which is what a live agent wants, so it scores
lower on these benchmarks (63.4% on LoCoMo, 77.7% on LongMemEval) than the
packed figure (79.0% and 85.3%).

## What the numbers say

1. **On LoCoMo, NoMem matches or beats Mem0's retrieval** with the same
   encoder, and writes and searches 10 to 20 times faster.
2. **On LongMemEval NoMem now also ranks individual turns better**: 78.7%
   vs 69.0% turn recall@5, sessions a tie. NoMem 0.3 was at 57.1%; its
   rank-based fusion let a long, wordy turn that repeats a query word beat a
   turn that is right in meaning. Score fusion plus a mild long-turn penalty
   closed that gap (checked on 124 held-out questions: 55.6% to 76.1%).
   On questions whose answer is in an assistant reply, where Mem0 had led,
   NoMem now leads on all 56 (89.3% vs 85.7%): a query cue spots questions
   about what the assistant said and favours its turns.
3. **Mem0 as normally used costs an LLM call per write.** NoMem never does.

## Mem0's published scores, and answer accuracy

Mem0 reports 92.5 on LoCoMo and 94.4 on LongMemEval for its managed
platform, and its paper reports 66.88 on LoCoMo for the open algorithm
(full-context reference: 72.90). Those are **QA accuracy (J)**: an LLM
answers from retrieved memories and another LLM judges the answer. They
measure something different from the retrieval recall above.

`benchmarks/qa_bench.py` measures the same thing for NoMem, with Mem0's own
answer and judge prompts and model (gpt-4o-mini), and runs Mem0 OSS, the
whole conversation and no memory through the identical pipeline. The LLM
sits only in the benchmark, never in NoMem. Measured on all 1,540 LoCoMo
questions with gpt-4o-mini and a 1,000-token context (one run, 2026-11-29):

| LoCoMo, 1,540 questions, 1,000 tokens | **J** | Gold answer in context |
| --- | --- | --- |
| NoMem search, packed | **72.1** | **48.8%** |
| NoMem `build_context()` | 70.7 | 47.5% |
| Mem0 OSS (`infer=False`), packed | 60.9 | 40.8% |
| No memory | 3.3 | 0.5% |
| Whole conversation, from Mem0's paper (~26k tokens) | 72.9 | |
| Mem0 with LLM extraction, from Mem0's paper | 66.88 | |

The two paper rows were measured by Mem0, not here, and averaged over 10 runs.
Mem0's LLM extraction was not run here, so 72.1 against 66.88 is not a like
for like comparison. Against Mem0 OSS with the same text, prompts, model and
budget, NoMem's packed search leads by 11 points.

`build_context()` scored 62.5 here on 2026-11-29. Since then it considers 30
matches instead of 5, lets them stretch to 90% of the budget, and dates them
with the full month name; it now trails packed search by 1.4 points, the cost
of keeping the latest turns, which help a live agent but rarely hold the
answer to a LoCoMo question (re-measured 2026-11-30, same setup).
The same check on LongMemEval (`benchmarks/lme_qa_bench.py`) used all 500
questions, LongMemEval's own reader and judge prompts, gpt-4o-mini, and a
1,000-token context (one run, 2026-11-29):

| LongMemEval, 500 questions, 1,000 tokens | **Accuracy** | Evidence turns in context |
| --- | --- | --- |
| NoMem search, packed | **76.0** | **85.3%** |
| NoMem `build_context()` (re-measured 2026-11-30) | 74.2 | 84.1% |
| Mem0 OSS (`infer=False`), packed | 70.4 | 78.0% |
| No memory | 9.2 | 0% |

The paper judges with gpt-4o, not gpt-4o-mini. Mem0's 94.4 is its managed
platform, so it is not comparable here.

Details, the published J table and the run commands are in
[`MEM0_COMPARISON.md`](https://github.com/saswattulo/NoMem/blob/main/benchmarks/MEM0_COMPARISON.md#end-to-end-answer-accuracy-llm-judged-j).

## Reproduce

```bash
pip install -e ".[embed]" "mem0ai[nlp]" fastembed
python -m spacy download en_core_web_sm
python benchmarks/mem0_bench.py --system mem0  --embedder potion
python benchmarks/mem0_bench.py --system nomem --embedder potion

# answer accuracy (LLM in the benchmark only; needs OPENAI_API_KEY)
python benchmarks/qa_bench.py --systems nomem,nomem-search,mem0,full,none
python benchmarks/lme_qa_bench.py --systems nomem,nomem-search,mem0,none
```
