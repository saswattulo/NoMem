---
date: 2026-12-22
area: benchmarks
status: blocked-on-raw-qa-rows
related:
  - research/2026-12-21-locomo-budget-qa-sweep.md
  - PR #76
  - PR #79
---

# LoCoMo 4K vs 8K: QA follow-up audit

## Scope
No new LLM calls, no repeated benchmark, no production changes. Review of
the published sweep and code at main `228ad5a5a74cf2a5478aae30236d1a1e3d4438e7`.
The original per-question LoCoMo QA rows were not found in the repository
tree, GitHub Actions artifacts, available scratch or Library search. This
is aggregate analysis, not a per-question failure analysis.

## Published paired-arm means (percentage points)
| Category | N | 4K/K100 | 4K/K200 | 8K/K200 | 8K minus 4K/K200 |
|---|---:|---:|---:|---:|---:|
| Single-hop | 841 | 85.7 | 86.4 | 85.7 | -0.7 |
| Multi-hop | 282 | 63.1 | 65.3 | 65.6 | +0.3 |
| Temporal | 321 | 78.8 | 78.8 | 73.5 | -5.3 |
| Open-domain | 96 | 51.0 | 46.9 | 52.1 | +5.2 |
| Overall | 1540 | 78.0 | 78.5 | 77.4 | -1.1 |

Weighted by category size, the temporal drop alone accounts for roughly
17 net fewer correct answers (321 × 0.053); the other categories
approximately cancel (-6 single-hop, +1 multi-hop, +5 open-domain).
These are implied net differences from rounded aggregates, not observed
counts of individual regressions or improvements. In particular the
reported 65.3% multi-hop value is not exactly attainable by ordinary
one-decimal rounding of an integer count over 282; recover the original
summary before treating the rounded table as exact. The overall 78.5 and
77.4 imply about 17 net fewer correct answers. The paired discordance
counts, significance interval, and causal explanation are unknown.

The 4K/K200 vs 4K/K100 advantage is small (+0.5 pp), with +2.2 pp multi-hop
and -4.1 pp open-domain. The 2K run (77.4 J, 1,972 context tokens) matches
the published 8K score at about 25% of its mean context length. The 4K/K200
reported batch spend ($0.52) is 46% lower than 8K ($0.96), not a quarter of
it; remember cache reuse makes per-arm evaluation costs order-dependent.

## Reproducibility issues to resolve before another paid run
- The sweep report states archival_ratio="auto". The merged qa_bench.py
  constructor passes K, pool, budget, counter, session and embedding only;
  the core constructor's archival_ratio is 0.3. This establishes a
  mismatch in the checked-in invocation, not proof of the settings used
  in the external runner (it might have had an uncommitted change).
  Recover exact run source hash, arguments and context-cache manifest.
- The opt-in deep_retrieval() preset sets archival_ratio="auto", so
  matching its score to this run is conditional on that verification.
- Plain NoMem() defaults to 3000 max_tokens in the audited core; 1K is
  the historical benchmark budget, not the bare constructor default.
- LoCoMo was already used for retrieval tuning. Do not call the budget
  sweep an independent held-out test or assert the small gaps significant.
- A temporal lost-in-the-middle mechanism is a hypothesis, not an
  established cause from category means.

## Recover and analyze the actual QA rows
Ask the agent which ran the paid sweep for the four original
`qa_*_rows.jsonl` files, the corresponding context caches and the run
manifest/source commit. Keep raw dialogue, question/answer text and API
cache out of public Git. If artifacts no longer exist, do not silently
replace them with new generations or mock scores.

With R2, R3 and R4 native rows available, run the dependency-free analyzer:

```sh
python research/2026-12-22-locomo-qa-followup/analyze.py R3_rows.jsonl R4_rows.jsonl --out private/r3-r4.json
python research/2026-12-22-locomo-qa-followup/analyze.py R2_rows.jsonl R3_rows.jsonl --out private/r2-r3.json
```

The script refuses missing or duplicate question IDs and mismatched
category, question or gold answer; computes paired movements, J/F1,
conversation-cluster bootstrap intervals and a lexical gold-word proxy.
The latter is not evidence recall. The output contains question IDs and
metrics only, no raw question, context, gold or answer text. The bootstrap
is exploratory with ten clusters. Synthetic tests checked the paired
counts, mismatched ID refusal and duplicate ID refusal; real-row execution
is blocked until the artifacts are recovered.

## Next experiment (after recovery)
1. Separate wrong-to-correct, correct-to-wrong, both-correct and both-wrong;
   use 10,000 paired conversation-cluster bootstrap replicates.
2. For temporal flips compare exact gold evidence turn coverage in the
   saved 4K/8K contexts, date-resolution correctness, position of evidence
   (normalized token index), competing dated facts, and judge/reader
   disagreements. Distinguish absent evidence from evidence present but
   ignored and from wrong-date arithmetic. Manually inspect a stratified
   sample without using the gold answer to design the retrieval policy.
3. Given the same 4K/K200 candidates, test a single query-based temporal
   ordering / date-anchor policy as a research-only option. Use the same
   official embedder, reader, judge, prompts and 4K cap. Keep non-temporal
   questions as controls; report any latency/accuracy trade-offs. Evaluate
   independently on unseen histories before promoting it.
4. No extra token-budget sweep or competitor runs. Any new paid QA should
   test newly changed contexts only, not rerun the existing four arms.
