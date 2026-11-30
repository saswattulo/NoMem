# NoMem vs Mem0

Mem0 OSS (`mem0ai` 2.2.1) against NoMem on the same LoCoMo and LongMemEval
questions, measured 2026-11-28/29 on 4 CPUs. The full write-up is
[`benchmarks/MEM0_COMPARISON.md`](https://github.com/saswattulo/NoMem/blob/main/benchmarks/MEM0_COMPARISON.md).

## Setup

Mem0 normally calls an LLM on every write to rewrite turns into facts. With
`infer=False` it stores turns verbatim and uses its own hybrid search
(Qdrant cosine plus BM25 over spaCy lemmas), so both systems hold the same
text. Each row gives both the same embedding model, and both pack their
search results best-first into 1,000 tokens.

## Retrieval, no LLM on either side

--8<-- "docs/_comparison_table.md"

## Answer accuracy

gpt-4o-mini answers and judges, using Mem0's own prompts on LoCoMo and
LongMemEval's own prompts on LongMemEval. One run, 1,000 tokens
(`build_context()` re-measured 2026-11-30, after it moved from 5 to 30
candidate matches).

| | LoCoMo J (1,540 q) | LongMemEval (500 q) |
| --- | --- | --- |
| NoMem search, packed | **72.1** | **76.0** |
| NoMem `build_context()` | 70.7 | 74.2 |
| Mem0 OSS (`infer=False`), packed | 60.9 | 70.4 |
| No memory | 3.3 | 9.2 |

## Mem0's published numbers

Mem0 reports 92.5 (LoCoMo) and 94.4 (LongMemEval) for its managed platform,
and its paper reports LoCoMo J 66.88 for the open algorithm with LLM
extraction (full conversation: 72.9, averaged over 10 runs). Those were
measured by Mem0 with different budgets (~7k tokens per query on the
platform), and its LLM extraction was not run here, so they are not like for
like with the tables above.

## Reproduce

```bash
pip install -e ".[embed]" "mem0ai[nlp]" fastembed
python -m spacy download en_core_web_sm
python benchmarks/mem0_bench.py --system mem0  --embedder potion
python benchmarks/mem0_bench.py --system nomem --embedder potion

# answer accuracy (needs OPENAI_API_KEY)
python benchmarks/qa_bench.py --systems nomem,nomem-search,mem0,full,none
python benchmarks/lme_qa_bench.py --systems nomem,nomem-search,mem0,none
```
