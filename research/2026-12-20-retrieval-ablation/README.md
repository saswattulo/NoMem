---
date: 2026-12-20
agent: ChatGPT (NoMem research and benchmark conversation)
area: benchmarks
status: tried
related:
  - research/2026-12-05-llm-free-robustness-findings.md
  - research/2026-12-05-locomo-failure-analysis/README.md
  - research/2026-12-20-token-budget-sweep/README.md
  - research/2026-12-20-longmemeval-qa-pilot/README.md
  - research/2026-12-21-cost-aware-packing/README.md
summary: Paired local experiments on candidate depth, archival allocation, packing cost, adaptive budgets and cross-encoder reranking.
---

# NoMem offline experiment suite
Run on 20 December 2026. Repository snapshot: saswattulo/NoMem main at 4c010d54129179118877d5b0559436726fc81e4a. No production source or remote branches were changed. The scripts implement local experimental configurations/policies against the unmodified NoMem API.

## Main results
- Native 4,000-token context recall, LoCoMo (1,531 answerable labelled questions): 85.48% at K=30, 89.81% at K=100, 90.07% at K=100 / 90% archival allocation. At 1,000 tokens, 80.39%, 80.49%, 80.55%.
- LoCoMo native K=50 at 2k yields 85.75%, K=100 85.83%; K=75 at 4k yields 89.47%, K=100 89.81%.
- Pool=200, K=200, rank-packed 8k yields 94.56% LoCoMo recall vs 90.33% for pool=100, K=100; search ceiling 94.88% vs 90.33%.
- LongMemEval (sample of 100, not full 470 answerable): token-aware rank packing 96.63% versus 92.05% standard rank packing at 4k; LoCoMo 89.64% versus 89.91%. LoCoMo corpus turn median 32 approximate tokens; sample LME turns median 106, assistant median 427.
- Adaptive budget (2k or 4k, margin <= .15 allocates 4k), calibrated on even LoCoMo conversation groups; odd groups recall 88.23% / 2889 used vs fixed 4k 89.35% / 3625. LME 90.30% / 2766 vs 92.05% / 3987.
- Cross-encoder sampled 100 LoCoMo questions (10 equally spaced from each conversation), with 500-token budget: no rerank 66.80%; K=20 rerank 73.45%; K=50 rerank 75.77%. No gain at 4k. Median extra rerank latency (concurrent load, one ONNX intra-op thread/worker) 301 ms and 910 ms respectively. Conditional rerank20, margin < .10, reranked 46%, recall 71.45%, mean added ~155 ms. Conditional thresholds were evaluated on this same sample and are exploratory.
- Existing targeted unit tests passed: 58 passed, 1 skipped.

## Reproduce
Clone the repository and check out the above commit; copy scripts/*.py into its benchmarks/ directory. Use Python 3.12, model2vec==0.13.0, numpy==2.3.5, onnxruntime==1.32.0, tokenizers==0.23.3. Fetch publicly available datasets using the repo's benchmarks/kit/fetch_data.sh script. Download model files from Hugging Face: minishlab/potion-base-8M (config.json, tokenizer.json, model.safetensors). For reranking use cross-encoder/ms-marco-MiniLM-L6-v2 (tokenizer.json, onnx/model_qint8_avx512_vnni.onnx; the platform-specific filename can differ). Set MODEL and RERANKER to respective local folders. Only the model files/data are external dependencies; no LLM API key needed.

```sh
mkdir -p results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TZ=UTC
python benchmarks/experimental_ablation.py --model "$MODEL" --dataset locomo --out results/locomo.jsonl --workers 8
python benchmarks/experimental_ablation.py --model "$MODEL" --dataset longmemeval --limit 100 --out results/lme.jsonl --workers 5
python benchmarks/experimental_rerank.py --model "$MODEL" --reranker "$RERANKER" --out results/rerank.jsonl --per-group 10 --workers 4
python benchmarks/experimental_depth.py --model "$MODEL" --out results/depth.jsonl --workers 7
python benchmarks/experimental_analysis.py --locomo results/locomo.jsonl --lme results/lme.jsonl --out results
python benchmarks/experimental_additional_summary.py --depth results/depth.jsonl --rerank results/rerank.jsonl --locomo results/locomo.jsonl --lme results/lme.jsonl --out results --lengths
python -m pytest -q tests/test_core.py tests/test_annotate_retrieval.py tests/test_rerank.py
```

### Input hashes
- LoCoMo dataset (commit 3eb6f2c585f5): SHA256 79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4
- LongMemEval dataset (commit 98d7416c24c7): SHA256 d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442
- Potion model SHA256 f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2
- Cross-encoder INT8 AVX512 VNNI ONNX SHA256 3573b6b9593cb2f75987a31815d409ca3dd8808629118fd20451bb1a5d90cec7

## Interpretation and limitations
- Metrics are mean fraction of reference evidence turns recovered per question, any-evidence and all-evidence recall; no answer generation, QA accuracy, hallucination, or abstention evaluation. LoCoMo omits category 5 and unresolved/no-evidence questions. LME uses the repository's deterministic 100-answerable-question subsample and clock. LoCoMo ingestion follows repo's caption-inclusive benchmark.
- Native context recall uses repository's evidence text substring criterion (raw or dated content); separate packing uses complete evidence turn IDs of lines included. Compare methods within each family. Pack lines use QA harness dates and roles and contain entire turns, not spans. ApproxCounter is approximate; budget assertions cover counter-based memory tokens only, not complete provider chat requests. Native assembly includes facts and recent conversation, while packed retrieval does not, so these are not fully interchangeable production prompts.
- For packing, candidates from real calls at K=30 and K=100 are reused; for native context assembly, searches are cached per query/depth, and measured assembly excludes search (depth CSV reports combined search + assembly). Diversity features and pack timings are separately logged. Concurrency and hardware affect latency. Cross-encoder truncates question/message pair to 256 model tokens by default.
- Native archival ratios above are initial/max reservations, not enforced actual allocation; 100% archival cap may still leave room for recent turns when retrieval cannot fill it.
- The adaptive policy grid was tuned exclusively using even-indexed LoCoMo conversations, then measured on odd groups and LME. Compared with a budget-matched *expected* randomized policy, not a single realized random run; improvement is small. Policy uses no gold labels at inference.
- Bootstrap intervals are exploratory paired percentile bootstraps (3,000 replicates): LoCoMo clusters by only 10 conversations, LME resamples questions; no multiple-comparison correction. Native K30->K100 at 4k estimated +4.34 pp, 95% interval [3.55, 5.11]; at 1k +0.10 pp [-0.13, 0.32]. Token-aware vs rank at LME 4k +4.58 pp [1.67, 8.17].
- No conclusion about production quality or actual costs from this experiment alone. Dataset-dependent differences motivate testing message profiles and task type, not applying one global policy. Reranking results are exploratory due to small sample. No paid APIs or upstream changes.

## Files
- scripts/experimental_ablation.py: native context ratios, exact search depths, packing variants (rank, MMR, weighted token cost, weighted query lexical coverage).
- scripts/experimental_depth.py: candidate-pool and top-k sweep.
- scripts/experimental_rerank.py: cross-encoder depth/latency comparison.
- scripts/experimental_analysis.py: summaries, adaptive policies and paired bootstrap.
- scripts/experimental_additional_summary.py: additional experiment summaries and corpus lengths.
- results/*.jsonl: question-level outputs; results/*.csv and *.json: summaries and methodology metadata. Dataset source text is not included beyond question text in experiment outputs.

## Repository archival note
This experiment is distinct from the earlier failure analysis: that study diagnosed wrong answers at a 1,000-token context budget, while these runs systematically vary budgets, candidate depth, and allocation (including LongMemEval). Earlier work already tested rerank variants; the new depth/budget and latency grid measures the cost vs context-budget interaction, not a new reranker. No production change was shipped.

Historical raw per-question logs were retained in the original private experiment archive. As with the existing failure analysis, this Git directory preserves reproducible scripts, summaries, hashes, and reported results without adding multilines of generated JSONL to a small repository. Reproduce against the original commit rather than assuming current main is identical.

| Raw generated file | Bytes | SHA-256 |
|---|---:|---|
| `results/rerank.jsonl` | 133384 | `342ea6b82277d0a6fd0f7a9809ab396cf9b8b8bd3d4dd183092c7a85b39e7a7f` |
| `results/depth.jsonl` | 6374268 | `fb0f3223da734199c4d5be30771650a54796303a4905e258d145f460d871bdad` |
| `results/lme.jsonl` | 466059 | `f4f882ffc911a86db207aac0905e9004f265662d13367705f832725cc0977c77` |
| `results/locomo.jsonl` | 7089070 | `0a1515ad7da3fcccc75043ff7b4de815e51bf8dea563ba294c011225dd517142` |


## Follow-up: validate the opt-in Top-K implementation (2026-12-20)

The earlier candidate-depth experiments motivated an opt-in production
setting, `NoMem(retrieval_top_k="auto")`. It retains the fixed K=30 default,
selects 30/50/100 for total context budgets up to 1k/up to 2k/above 2k,
and does not change ranking, archival allocation or direct search. See
`docs/decisions.md` for the rationale. The implementation commit tested
here is `6472c17f61ec619503628fb008cd7f288c9da152`, based on main at
`12565e833441169dc46a7ad2bf183dab10021735`.

The paired validation script calls the real `build_context` for fixed 30
and automatic depth on the same questions, without caching search results.
At 1k it also asserts that the structured messages and token counts are
identical between modes. It asserts budget compliance and the selected
automatic depth for every query. The implementation reproduced the earlier
experimental numbers on all 1,531 LoCoMo questions with resolved evidence
(categories 1–4; captions included; duplicate evidence IDs counted once).

| Total budget | Fixed K=30 recall | Auto K | Auto recall | Change (pp) | Fixed / auto build p50 (ms) | Fixed / auto build p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 80.39% | 30 | 80.39% | 0.00 | 14.97 / 15.10 | 28.80 / 27.92 |
| 2,000 | 84.11% | 50 | 85.75% | +1.64 | 16.01 / 21.46 | 30.55 / 42.42 |
| 4,000 | 85.48% | 100 | 89.81% | +4.34 | 17.72 / 46.25 | 39.35 / 88.56 |

All 9,186 context builds fit the configured approximate token budget.
The 4k all-evidence recall rose from 78.64% to 83.41%; deep retrieval
increased latency. The measured p50/p95 include real search and context
assembly in 7 workers on 9 vCPUs (AMD EPYC 9V74), with concurrent test
load, so they are not isolated single-query latency measurements.

Tests: 550 passed, 20 skipped, 16 stress tests deselected by the standard
pytest configuration, including 21 new focused tests. The xenon complexity
check passed. Python 3.12.16, SQLite 3.55.0, Model2Vec 0.13.0, NumPy 2.3.5,
ApproxCounter; the dataset and model hashes match the earlier experiment
above. This validates the implementation on the same dataset, not a
held-out policy-tuning experiment or QA accuracy evaluation. The
LongMemEval and rules-only validation runs were interrupted by an execution
environment restart before final summaries were available; no results from
those runs are claimed here. The completed LoCoMo JSON summary was restored
from captured console output.

Reproduce from the repository root (with the same pinned dataset/model):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TZ=UTC
SCRIPT=research/2026-12-20-retrieval-ablation/scripts/validate_adaptive_top_k.py
python "$SCRIPT" --dataset locomo --model "$MODEL" --workers 7 --out locomo-topk.json
python "$SCRIPT" --dataset longmemeval --model "$MODEL" --limit 100 --workers 7 --out lme-topk.json
# Omit --model for rules-only comparisons.
```

Completed output: `results/adaptive_top_k_validation_locomo.json`.


## Completion of the interrupted validation (2026-12-20)

All three unfinished comparisons from the initial implementation run have
now been completed: LoCoMo rules-only (1,531 answerable questions with
resolvable evidence), LongMemEval-S hybrid (100 answerable sampled questions),
and LongMemEval-S rules-only (the same 100-question sample). The earlier
LoCoMo hybrid result was already complete and was not rerun. The same pinned
datasets, Model2Vec weights, ApproxCounter, budgets, exact native assembly,
and default ranking/allocation were used. All 35 Python production source
files match the Git blob hashes of PR #70's earlier head
`f565daae0ce442c9fbc6b9f3c2e2534dedb6c7db`. No production code changed.

| Dataset / retrieval mode | Budget | Fixed K=30 recall | Auto recall | Change (pp) | Improved / worsened / unchanged questions | Fixed / auto p50 (ms) | Fixed / auto p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo, rules-only | 1,000 | 77.34% | 77.34% | +0.00 | 0 / 0 / 1531 | 13.16 / 13.21 | 27.14 / 26.03 |
| LoCoMo, rules-only | 2,000 | 81.16% | 82.92% | +1.76 | 71 / 9 / 1451 | 14.53 / 19.11 | 31.46 / 38.62 |
| LoCoMo, rules-only | 4,000 | 82.95% | 87.64% | +4.69 | 146 / 17 / 1368 | 16.52 / 41.38 | 37.73 / 79.76 |
| LongMemEval, Model2Vec | 1,000 | 82.62% | 82.62% | +0.00 | 0 / 0 / 100 | 15.39 / 15.16 | 27.52 / 34.04 |
| LongMemEval, Model2Vec | 2,000 | 87.05% | 87.05% | +0.00 | 0 / 0 / 100 | 14.57 / 22.25 | 24.00 / 51.67 |
| LongMemEval, Model2Vec | 4,000 | 89.55% | 90.05% | +0.50 | 1 / 0 / 99 | 16.15 / 51.97 | 27.73 / 83.30 |
| LongMemEval, rules-only | 1,000 | 78.03% | 78.03% | +0.00 | 0 / 0 / 100 | 15.09 / 15.77 | 29.42 / 31.66 |
| LongMemEval, rules-only | 2,000 | 82.87% | 83.87% | +1.00 | 1 / 0 / 99 | 13.73 / 22.43 | 32.54 / 54.69 |
| LongMemEval, rules-only | 4,000 | 84.67% | 85.42% | +0.75 | 2 / 0 / 98 | 15.88 / 51.23 | 54.58 / 98.01 |


The three new runs completed 10,386 native context builds, with zero
ApproxCounter budget overruns. Including the completed hybrid LoCoMo run,
the four comparisons total 19,572 builds with zero overruns. At 1k,
messages and token counts were asserted identical for fixed and automatic
depth for every question. At 4k the model-free LoCoMo run gains 4.69 pp,
while LongMemEval gains only 0.50 pp (hybrid) or 0.75 pp (rules-only).
The hybrid LME gain is driven by one question with improved partial evidence;
99 are unchanged. Deep retrieval increases build latency in both datasets.
The modest LME gains on 100 questions are exploratory, not full-dataset
estimates; no QA answers or reader/judge calls were made. This supports
retaining the opt-in policy rather than making deeper retrieval the default,
and testing cost-aware packing for the longer LME messages before increasing
candidate depth further.

Timing: seven worker processes, UTC, 9 vCPUs (AMD EPYC 9V74), Python
3.12.16, SQLite 3.55.0, Model2Vec 0.13.0, NumPy 2.3.5.
The rules-only LoCoMo and hybrid LME runs overlapped briefly, so latency
includes concurrent load and is not a controlled single-query measurement.
Input hashes match the pinned inputs documented above. Total wall time
for each of the new runs, excluding download/setup and dataset loading:
42.08 s (LoCoMo rules), 138.65 s (LME hybrid), 113.87 s (LME rules).
All four configurations' complete summaries are stored in
`results/adaptive_top_k_validation*.json`; the prior LoCoMo hybrid
summary has no resumed_groups field because it predates checkpointing.

### Restart-safe reproduction

The validation script now supports `--checkpoint DIRECTORY`. A manifest
binds the checkpoint to the dataset and model file hashes, question count,
selection limit, source hashes, Python version, and worker count. Per-group
JSON results are atomically replaced as each group completes. Rerunning with
identical arguments reuses completed groups; incompatible manifests are
rejected. A resume reports the current invocation's wall time and the number
of reused groups; per-query latency from completed groups is retained,
not remeasured. A completed LoCoMo rules run was resumed from all ten
group checkpoints; its metric arrays matched exactly, and a different
worker count was correctly rejected. The new three measurements were
uninterrupted (zero reused groups).

```sh
# After fetching the pinned datasets and weights, from repository root:
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TZ=UTC
SCRIPT=research/2026-12-20-retrieval-ablation/scripts/validate_adaptive_top_k.py
mkdir -p results
python "$SCRIPT" --dataset locomo --workers 7 --checkpoint results/locomo-rules-checkpoint --out results/locomo-rules.json
python "$SCRIPT" --dataset longmemeval --model "$MODEL" --limit 100 --workers 7 --checkpoint results/lme-hybrid-checkpoint --out results/lme-hybrid.json
python "$SCRIPT" --dataset longmemeval --limit 100 --workers 7 --checkpoint results/lme-rules-checkpoint --out results/lme-rules.json
```

Checkpoints contain question IDs and metric rows only; they are working
files. The repository preserves the reproducible runner and aggregate
summaries rather than checking in large generated checkpoints.

2026-12-21 follow-up: [native cost-aware packing validation](../2026-12-21-cost-aware-packing/README.md) tests the same cost exponent inside NoMem's real two-pass budget packer. It is not directly interchangeable with the ranking-only packing results above.
