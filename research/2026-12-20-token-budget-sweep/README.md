---
date: 2026-12-20
agent: ChatGPT (NoMem research and benchmark conversation)
area: benchmarks
status: tried
related:
  - research/2026-12-05-llm-free-robustness-findings.md
  - research/2026-12-05-locomo-failure-analysis/README.md
  - research/2026-12-20-retrieval-ablation/README.md
  - research/2026-12-20-longmemeval-qa-pilot/README.md
summary: Token-budget sweep on LoCoMo and LongMemEval: deeper rank-packed retrieval outperforms the default working-memory allocation at large budgets.
---

# NoMem token-budget sweep — December 20, 2026

## Scope
NoMem main commit `4c010d54129179118877d5b0559436726fc81e4a`.
No repository changes were made, and no generative model or paid API was called.
LoCoMo: entire pinned dataset (10 conversations, 1,531 answerable questions with resolvable evidence). LongMemEval: 100 evenly spread answerable questions selected using the repository's `longmemeval_bench.select(data, 100)` implementation, out of 470 answerable questions. Abstention questions were excluded, as in the repository's retrieval-only benchmark.

Budgets: 250, 500, 1000, 2000, 4000, 8000. ApproxCounter, SQLite in-memory, UTC, default retrieval settings. Model2Vec 0.13.0, NumPy 2.3.5, Python 3.12.16. Optional model: minishlab/potion-base-8M (256 dimensions).
Data pins: LoCoMo 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376; LongMemEval 98d7416c24c778c2fee6e6f3006e7a073259d48f.
SHA-256:
- LoCoMo JSON: 79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4
- LongMemEval JSON: d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442
- Model weights: f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2

## Reproduce
Check out the specified commit and run the repository's data-fetch script. Copy the two Python scripts in this archive into the checkout or run them by absolute path with the checkout as working directory. Make an isolated virtual environment and install `pip install -e ".[embed]"` for the hybrid runs (tested with the package versions above). To download the model locally, use the standard Model2Vec model downloader or Hugging Face snapshot download; pass its local path or model ID with `--model`.

```sh
bash benchmarks/kit/fetch_data.sh
export TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python budget_sweep.py --dataset locomo --workers 4 --output locomo-rules.jsonl
python budget_sweep.py --dataset locomo --model minishlab/potion-base-8M --workers 4 --output locomo-hybrid.jsonl
python budget_sweep.py --dataset lme --model minishlab/potion-base-8M --limit 100 --workers 8 --output lme-hybrid-100.jsonl
python summarize.py summary.csv locomo-rules.jsonl locomo-hybrid.jsonl lme-hybrid-100.jsonl
```

## Metrics and caveats
- Evidence recall is the mean per-question fraction of labeled evidence turns whose full original or date-resolved text occurs in the returned context. This matches repository retrieval benchmark scoring. The direct-ID metric independently checks selected source IDs; ID recall may not count snippets in conflict text/facts, and substring matching may count duplicate text.
- Any- and all-evidence metrics count questions with at least one and all evidence turns recovered, respectively.
- Packed search uses top 100 results, dated lines and greedy packing, mirroring the repository's QA harness; build_context uses the repository defaults (retrieval_top_k=30, working memory, facts, flexible archival slice). These are intentionally different context strategies, not an isolated experiment about packing only.
- The same store is reused within each conversation/haystack, with budget ordering shuffled reproducibly for each question. LoCoMo preserves dataset timestamp and image captions; LongMemEval uses its question date, as in existing bench.
- Latency is indicative, not an isolated single-thread throughput measurement: concurrent processes and overlapping runs cause contention. Packed timing uses cached search and excludes preparation of dated lines, so do not make direct performance claims comparing that value to full build_context latency.
- Token counts and overruns use ApproxCounter, not a model-specific tokenizer. Zero reported overruns do not prove strict enforcement for arbitrary prompts/model tokenizers.
- Retrieval recall is not answer accuracy; a reader model and evaluation judge are needed to measure QA accuracy. No paid QA experiment was run.
- The LongMemEval sample is not a full dataset evaluation. A full rules-only LongMemEval run was started and intentionally halted to use a timely representative hybrid sample; incomplete results are excluded.
- NoMem's existing 1,000-token figures are historical results with potentially differing commit/environment/model versions. Compare budget levels within this run.

## Repository archival note
This experiment is distinct from the earlier failure analysis: that study diagnosed wrong answers at a 1,000-token context budget, while these runs systematically vary budgets, candidate depth, and allocation (including LongMemEval). Earlier work already tested rerank variants; the new depth/budget and latency grid measures the cost vs context-budget interaction, not a new reranker. No production change was shipped.

Historical raw per-question logs were retained in the original private experiment archive. As with the existing failure analysis, this Git directory preserves reproducible scripts, summaries, hashes, and reported results without adding multilines of generated JSONL to a small repository. Reproduce against the original commit rather than assuming current main is identical.

| Raw generated file | Bytes | SHA-256 |
|---|---:|---|
| `locomo-rules.jsonl` | 6607938 | `48279a6c5b9bc1e555b912d163b8b0a9e28d0a8783b172d5a82af6c320177902` |
| `locomo-hybrid.jsonl` | 6609888 | `a2367fc7a977085ea3ddf1d0fac86af3923e9d3cd948708618ca75ba1d117444` |
| `lme-hybrid-100.jsonl` | 446027 | `66c12dd20b39f0e6a0a138a66ca4bdd2fd38b4d3851f926e16f2c77b686d8718` |
