---
date: 2026-12-20
agent: ChatGPT (NoMem research and QA benchmark conversation)
area: benchmarks
status: tried
related:
  - research/2026-12-20-token-budget-sweep/README.md
  - research/2026-12-20-retrieval-ablation/README.md
  - research/2026-12-05-locomo-failure-analysis/README.md
summary: Local CPU 16-question LongMemEval-S QA pilot; 4k cost-aware recall rises from 79.17% to 97.22%, but rubric-reviewed QA stays 50% for both NoMem contexts; small local judge is lenient.
---

# LongMemEval-S local QA pilot

The older tests measured evidence recall, not answer correctness. This protocol checks whether the token-aware packing gains transfer to generated answers. It reuses the repo's ingestion/clock and official per-type judge prompt and does not add an LLM to NoMem.

- Code snapshot: 39ac5b291ab285220d5b22649063bb81c97210a5 (current main when the trial began).
- Pilot: 2 deterministic evenly spaced answerable items per type from the prior 100-question LongMemEval sample (12 answerable) and 4 evenly spaced abstention items from the full 500. This is deliberately small and balanced, not a representative full benchmark.
- Native 1k K30 (defaults), cost-aware rank packing 4k K100, oracle labelled turns (no reference answer in reader). The script also supports rank 1k and cost-aware 2k. No evidence labels used for retrieval or packing; labels are used for measuring recall and constructing the oracle.
- Local reader/judge: Qwen2.5-1.5B-Instruct Q4_K_M (same local model for both), llama.cpp, greedy decode with a concise fixed reader prompt and official per-type judge prompts. Strict yes/no verdicts; invalid outputs will be reported. This is not the official GPT-4o-judged result.

The paired reader/judge run finished for all 16 questions and three configurations (48 reader calls plus 48 judge calls).

## Reproduction details

Pinned data: LongMemEval-S cleaned at dataset commit 98d7416c24c778c2fee6e6f3006e7a073259d48f (SHA-256 d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442), fetched with `benchmarks/kit/fetch_data.sh`. Embedding model `minishlab/potion-base-8M` (weight SHA-256 f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2), model2vec 0.13.0, numpy 2.3.5, Python 3.12.16, UTC.

Reader and judge model: [Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) revision 91cad51170dc346986eccefdc2dd33a9da36ead9, file `qwen2.5-1.5b-instruct-q4_k_m.gguf` (SHA-256 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e, ~1.1 GB, Apache-2.0). CPU binary llama.cpp b13547 (f8de65784), official Ubuntu x64 tar SHA-256 def176c2c32f622a9a1eab3b02a07f73d213533294aa42ef840aefb1eaa41c56. CPU AMD EPYC 9V74, 9 allocated vCPUs, 9.7 GiB RAM, no exposed GPU. The 16 histories were indexed with six processes; reader/judge used one server slot with eight batch/inference threads.

```sh
# From pinned repo checkout with research scripts copied in.
bash benchmarks/kit/fetch_data.sh
pip install model2vec==0.13.0 numpy==2.3.5
export TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
R=research/2026-12-20-longmemeval-qa-pilot
python "$R/local_qa.py" prepare --embedder /path/to/potion --contexts contexts.jsonl --per-type 2 --abstention 4 --workers 6
# In separate terminal, with llama.cpp runtime libraries on its library path:
llama-server -m /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080 -ngl 0 -t 8 -tb 8 -c 8192 -np 1 -b 2048 -ub 512 --no-warmup
python "$R/local_qa.py" run --contexts contexts.jsonl --results qa-results.jsonl --configs native1000,cost4000,oracle
python "$R/local_qa.py" summary --contexts contexts.jsonl --results qa-results.jsonl --summary local-summary.json --configs native1000,cost4000,oracle
python "$R/evaluate_audit.py" --contexts contexts.jsonl --results qa-results.jsonl --audit "$R/results/audit.jsonl" --out audit-summary.json
python "$R/diagnose_latest.py" --contexts contexts.jsonl --out diagnostic.json
```

The QA requests use identical concise reader prompts for all variants (not the repository's official CoT reader prompt), max 96 output tokens, temperature 0, top_k 1, seed 42. The cost-aware strategy sorts all K100 candidates by fusion score divided by the same quarter-power dated-line token cost as the earlier retrieval ablation. The repo's official LongMemEval per-type judge prompts are used verbatim, with output limited to eight tokens; yes/no parsing is strict. The same Qwen 1.5B model judges its own model family's outputs, so **do not treat this judge as an independent authoritative evaluator**. It can accept incorrect answers.

A secondary ChatGPT rubric review was performed using shuffled opaque case IDs, reference question, answer/rubric and generated answer. Variant and local verdict were withheld from the review cases (the same assistant had managed the trial, so this is not a fully independent blinded human adjudication). All audit decisions and reasons are retained. Full benchmark publication should use a separate capable, pre-specified judge, e.g. the official GPT-4o judge, with sampled human checks. Multiple comparisons, small sample, reader truncation, and statistical power constrain interpretation.

Native context recall uses the benchmark's substring method; packed uses whole selected evidence-turn IDs. No evidence recall is computed for abstentions. ApproxCounter counts only memory context, while llama.cpp actual prompt token counts include template, instructions, date and question. Oracle includes all marked evidence turns, even if they contain conflicting old and new information; this is diagnostic, not a deployable baseline and not necessarily an upper bound on the reader's accuracy. For abstention, no marked evidence may make the oracle artificially easy, so report abstention separately. The local run used no paid APIs. This is not a new canonical score.

Historical reference: at the current snapshot the project's root README reports GPT-4o-mini reader/judge at 1k context (LoCoMo, 1,540 q: packed 75.4%, native 74.9%; LongMemEval, 500 q: packed 76.0%, native 74.2%). Those are previously published repo QA results, not this pilot and not directly comparable to local Qwen + a concise prompt or the tiny stratified sample. See the repository's `benchmarks/lme_qa_bench.py` and the [LongMemEval official evaluator](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py).

## Failure diagnostic found during the pilot

One knowledge-update case (ID 2698e78f) has both older and newer frequency statements in the labelled evidence. All three contexts gave the outdated answer. The post-hoc one-case oracle probe reproduced the mistake after reversing the dated evidence order and after adding a reader instruction to prefer newer conflicting statements. This supports investigating explicit slot validity/reader-facing conflict annotations (already proposed in the earlier robustness report), but the probe is not a general effect estimate. It must not be cited as evidence for a production default.


## Completed pilot results (exploratory)

| System | Context recall (12 answerable) | Avg memory tokens (16) | Actual mean prompt tokens (16) | Local judge QA (16) | ChatGPT rubric-reviewed QA (16) | Median reader latency |
|---|---:|---:|---:|---:|---:|---:|
| Native 1k K30 | 79.17% | 885 | 976 | 62.50% (10/16) | 50.00% (8/16) | 6.38 s |
| Cost-aware packed 4k K100 | 97.22% | 3,965 | 4,111 | 68.75% (11/16) | 50.00% (8/16) | 28.07 s |
| Oracle marked turns | 100.00% | 124 | 271 | 68.75% (11/16) | 56.25% (9/16) | 2.18 s |

| System | Answerable local judge (12) | Answerable review (12) | Abstention local judge (4) | Abstention review (4) |
|---|---:|---:|---:|---:|
| Native 1k K30 | 58.33% | 50.00% | 75.00% | 50.00% |
| Cost-aware packed 4k K100 | 75.00% | 50.00% | 50.00% | 50.00% |
| Oracle marked turns | 66.67% | 50.00% | 75.00% | 75.00% |

The two NoMem variants correctly answered the **same eight questions** in the secondary review. There were no reviewed paired wins or losses, despite a +18.06 percentage-point evidence-recall gain. The 4k context cost ~4.4x the median local reader latency. The local judge gave 7 positive verdicts out of 48 that the secondary review considered wrong (including an incorrect count and incorrect event ordering), 0 false negatives against that review and 0 invalid verdicts. The local judge's leniency made the 4k context appear to outperform the 1k context on answerable QA; it did not on the rubric review. One native and three 4k outputs reached the 96-token completion cap, which may have affected correctness. Total timed reader inference 647.3 s and local judge 33.7 s, not including context building, downloading or model start-up.

Context-only (all five prepared variants; no QA scores for rank1000 or cost2000):

| Context | Mean approximate tokens (16) | Mean evidence recall (12) |
|---|---:|---:|
| Native 1k | 885 | 79.17% |
| Rank-packed 1k | 992 | 79.17% |
| Cost-aware 2k | 1,987 | 90.28% |
| Cost-aware 4k | 3,965 | 97.22% |
| Oracle | 124 | 100.00% |

The core lesson is **retrieval recall is not QA accuracy**. Under the deliberately small reader, neither improved recall nor perfect labelled context guaranteed successful reasoning. This local pilot does not establish that the retrieval change is bad for a larger LLM; use the same capable reader and independent judge on the full LongMemEval-S 500-question set at multiple token budgets, including a rank-packed 1k control and 2k/4k cost variants, before selecting a production QA optimum.

## Saved artifacts

- `results/context-metrics.jsonl`: 80 budgeted context records, excluding source histories and reference answers.
- `results/qa-results.jsonl`: 48 generated answers, opaque question IDs, local verdicts, token counts and timing; no raw histories/reference answers.
- `results/audit.jsonl`: 48 secondary rubric decisions and reasons with hashed case IDs.
- `results/qa-summary.json`, `results/audit-summary.json`: local judge and paired audit summaries.
- `results/diagnostic.json`: 3 post-hoc oracle-reader ordering/prompt variants, all incorrect.
- `local_qa.py`, `evaluate_audit.py`, `diagnose_latest.py`: runnable scripts; QA outside the memory pipeline.

No canonical decisions, CHANGELOG or production source changed. Status "tried" applies only to the experiment, not to feature adoption or a release.
