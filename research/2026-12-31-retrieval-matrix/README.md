---
date: 2026-12-31
agent: ChatGPT (NoMem experimental review; local only pending user review)
area: retrieval
status: tried
related:
  - research/2026-12-31-iterative-retrieval/
  - research/2026-12-25-deep-retrieval-evidence-audit/
  - docs/decisions.md
  - PR #100
summary: Local 28-configuration matrix, full corrected LoCoMo audit, disjoint validation and structured probes. No robust new retrieval default; event-time history and rendering memoization deserve targeted evaluation.
---

# Experimental matrix (research-only)

Full results are in `locomo_summary.json.gz`, `validation_summary.json.gz`, `lme_summary.json.gz`, the matching gzip-compressed paired delta/CI files and compressed per-question numeric rows. Decompress the .json.gz summary and paired files with gzip -dc. No raw dataset question or memory text is saved in the result rows. The structured probes are synthetic authored cases. The full LoCoMo baseline measured 90.62% macro context recall and 84.28% all-evidence coverage (1,533 questions); 117 old native context-count/token results and all previous R@200/R@20 counts were reproduced. 227 disjoint additional LoCoMo questions and 40 LongMemEval-S items disjoint from the previous 24 were compared. 7,734 context builds with zero budget overruns, no paid calls. The oracle is explicitly gold-aware diagnostic only.

28 distinct arms were tested. Pool400 pilot +1.07 pp but validation -0.81 pp; temporal-aware packing validation +0.22 pp, one gained fully covered question; native cost packing harms LoCoMo but benefits small LME pilot; chain-aware strategies did not improve final context; global decay regresses. No new retrieval default recommended. Ordered event-time replay plus narrow location normalization recovered 29/29 design and 15/15 new synthetic as-of cases, but is not a practical full-replay production approach. Native render-line memoization parity passed 12 full LoCoMo text/messages/token/log pairs, 16 synthetic parity pairs, and matched 117 prior native context counts/tokens; benchmark-only cache means cached timings are not production-latency numbers. Single-process native latency separately tested on 12 questions.

## Reproduction
From NoMem root: use pinned source commit and data/model hashes in the prior experiment's run_manifest.json, Python + model2vec 0.13.0, tokenizers 0.23.3, numpy 2.6.0, TZ=UTC, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, TOKENIZERS_PARALLELISM=false.
- `run_matrix.py --dataset locomo --data LOCOMO --audit AUDIT --old-rows PRIOR_LOCOMO_ROWS_GZ --model POTION --out OUT --workers 6 --full-baseline` (default 20 arms).
- `run_matrix.py --dataset locomo --data LOCOMO --audit AUDIT --old-rows PRIOR_LOCOMO_ROWS_GZ --model POTION --out OUT --workers 6 --validation-per-category 6 --modes baseline deep_pool100 deep_pool300 deep_pool400 deep_pool600 selective_deep temporal_clock temporal_pack temporal_both deep_temporal_pack adaptive2_4k query_parts query_cover native_cost`.
- `run_matrix.py --dataset lme --data LME --old-rows PRIOR_LME_ROWS_GZ --model POTION --out OUT --workers 2 --limit 40`.
- `paired.py --rows ROWS_JSONL --out PAIRED_JSON (decompress .jsonl.gz first)`. Cluster bootstrap 3,000 draws.
- `structured_probes.py --model POTION --out OUT_JSON`; `slot_replay.py --out OUT_JSON`; `native_latency.py --data LOCOMO --audit AUDIT --model POTION --out OUT_JSON`.

No production code or default changed. No full runtime suite, full LongMemEval, paid QA, or production-scale expansion run. Results are recorded for review; do not ship new defaults on this evidence. See report.md for full tables.
