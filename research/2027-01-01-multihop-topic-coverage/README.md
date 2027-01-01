---
date: 2027-01-01
author: Saswat Tulo
area: retrieval
status: research-only, offline gate passed, judged QA gate missed
related: [100, 101, 103]
---

# Multi-hop evidence coverage via speaker-conditioned topic retrieval

**Keep subject_union research-only.** The evaluation gain was 2.40 percentage points against a 3-point minimum.
Do not merge or enable new retrieval defaults. Previous recursive Hybrid3
changed J from 60.28% to 60.64%, F1 fell, and complete evidence was unchanged.
Many category-1 questions instead aggregate independent facts about one or
two named people. This experiment removes the explicit speaker label from
the auxiliary query embedding and ranks source turns by the remaining topic
within each named speaker. The native retriever remains the primary ranker.

## Results

Pinned v0.10.0 (e084817b0b43c5903451e8b5cf1ad8fd97deef57), 4,000
ApproxCounter tokens, K200/pool200, auto archival, guard off (only for
compatibility with PR103), local Potion base 8M. Three arms, 1,191 builds:
281 audited multi-hop questions and 116 seeded non-multi-hop controls.
One category-1 case is excluded from evidence metrics because not every
audited source ID maps; the canonical judged cohort remains 282.
All present runtime and benchmark source files (31 of 39 matched repository
blobs) were verified against the pinned commit; absent files were unused
optional integrations and py.typed. Python 3.12.16, model2vec 0.13.0,
NumPy 2.6.0, tokenizers 0.23.3; UTC, BLAS threads=1. Dataset, audit and
three core model files verified by SHA256. No network or API calls.
No production code changes.

| Split, metric | Native | Subject union | Union + topic coverage |
|---|---:|---:|---:|
| Development: R@200 (74) | 90.86 | 91.80 | 91.80 |
| Development: context recall | 81.23 | 84.09 | 84.09 |
| Development: all evidence | 49/74 | 52/74 | 52/74 |
| Evaluation: R@200 (207) | 85.28 | 86.37 | 86.37 |
| Evaluation: context recall | 74.67 | 77.59 | 77.63 |
| Evaluation: all evidence | 95/207 | 108/207 | 108/207 |
| Evaluation: controls macro context recall (84) | 89.24 | 88.45 | 88.45 |

Evaluation partition full-evidence gain +6.28 pp (95% conversation-cluster
bootstrap interval +3.35 to +10.26 pp; 7 conversation clusters, 3,000 draws).
Subject union macro context recall +2.92 pp (interval +2.13 to +3.81).
25 questions gained evidence turns, 3 lost some; 13 became fully covered,
none lost full coverage. In development the mean gain was +2.86 pp and
complete coverage improved by 3/74. Across all 281 mapped multi-hop cases
complete evidence rose from 144 to 160, with no full-coverage losses.
Evaluation controls: −0.79 pp macro context recall, complete evidence 69→70.
These are exploratory paired results on an evaluation conversation partition
not used to inspect failure examples for this prototype; all conversations
were previously benchmarked, not an independent unseen dataset.

Missing candidates among incomplete evaluation cases fell from 75 to 69;
cases with complete candidates but packing misses fell from 37 to 30.
No counted-budget or scope violations in the entire run (max 4,000).
The diversified packing ablation adds only 0.04 pp macro context recall
on evaluation, no gain in fully covered questions. Prefer simpler subject
union for next-stage QA. Both arms share the same candidate set; auxiliary
timing includes MMR planning even in subject union, p50 about 25 ms for
evaluation multi-hop. Cached assembly time is not standalone native
latency. Full transcript auxiliary indexing/scanning is not a scalability
claim; production would need a bounded scoped index with mutation handling.
Speaker prefixes can be ambiguous; native remains the fallback. This is
not an unrestricted coreference/relationship resolver. Scope checks used
isolated immutable conversation fixtures and small unit checks, not a
production multitenant qualification.

## Reproduce evidence stage

From the pinned release checkout with this research directory added:

    export PYTHONPATH=. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    R=research/2027-01-01-multihop-topic-coverage
    python "$R/test_coverage.py"
    python "$R/test_judge_score.py"
    python "$R/run.py" --data "$LOCOMO_JSON" --audit "$AUDIT_JSON" --model "$POTION_DIR" --out "$SCRATCH/topic-evidence" --groups 0 1 2 --workers 3
    python "$R/run.py" --data "$LOCOMO_JSON" --audit "$AUDIT_JSON" --model "$POTION_DIR" --out "$SCRATCH/topic-evidence" --groups 3 4 5 6 7 8 9 --workers 5

See [frozen protocol](PROTOCOL.md), [aggregate results](evidence-summary.json),
[conversation-level metrics](evidence-by-conversation.json), and
[compact metric-only rows](evidence-rows.json). Local evidence run passed
the preregistered point-estimate gate and seven targeted synthetic tests
passed (five retrieval, two judge journal/pair checks).

## Paired judged QA results

[Aggregate results](judge-summary.json) · [Offline preflight](judge-preflight.json)

| Multi-hop subset | Pairs | Judge accuracy baseline → candidate | Change (pp) | Cluster 95% interval (pp) | Token F1 baseline → candidate | Gains / losses |
|---|---:|---:|---:|---:|---:|---:|
| All ten conversations | 282 | 60.28 → 62.06% | +1.77 | −0.32 to +3.80 | 38.93 → 39.23 | 8 / 3 |
| Evaluation, conversations 3–9 | 208 | 59.62 → 62.02% | +2.40 | +0.50 to +4.31 | 35.75 → 36.24 | 5 / 0 |

Changes use unrounded scores. The evaluation gained five correct answers. Seven were needed for the 3 pp gate. Full-cohort accuracy and F1 both improved and all calls resolved with valid outputs. The gate still failed. The 5,000-resample conversation bootstrap has only seven evaluation clusters. These conversations have been benchmarked before. Independent fresh-domain and non-multi-hop validation remain necessary before promotion.

| Evidence diagnostics | Candidate retrieval gaps | Packing gaps | Wrong with all evidence |
|---|---:|---:|---:|
| All, baseline → candidate | 89 → 82 | 48 → 39 | 40 → 46 |
| Evaluation, baseline → candidate | 75 → 69 | 37 → 30 | 25 → 31 |

Gap counts cover supported questions with incomplete packed evidence, split by whether retrieval already missed evidence. More questions had full evidence available, so raw wrong-with-all counts alone cannot establish a reader regression.

The private run verified the PR103 journal and matched every baseline context digest, request pair, judge label and F1. Ten candidate contexts also matched baseline. Replaying both arms from journals reproduced all 564 scored rows. No baseline was repurchased. The run reused 585 distinct prior keys, including judge prompts identified after answer generation. It made 272 new reader and 47 new judge calls, all gpt-4o-mini-2024-07-18 with stop finishes. No unresolved requests. At $0.15/$0.60 per million input/output tokens, reported usage of 1,216,533 input and 2,052 output tokens costs $0.18371115 before credits or discounts, below the $0.32080425 preflight estimate and approved $0.35 cap. Context files include variable timing fields, so use per-context digests to compare builds.

## Reproduction and original preflight notes

**Paired contexts already prepared locally** for all 282 canonical category-1
questions (564 contexts). Twenty native-vs-memoized full-response parity
checks passed. All 282 native context digests exactly match the published
PR103 baseline; 10 subject-union context digests also match the prior native
arm. Canonical answer/judge prompt hashes match PR103; local mock reader/judge
pipeline passed for all 282 pairs, not actual QA scoring. The initial mock workspace lacked the private journal. Reuse only exact request keys after verifying the
original private journal, original model, completion cap, actual returned
snapshot, finish reason and full prompt identity. Never use aggregate
scores as paired outcomes or copy old costs into new cost.

Execution in existing credentialed coding workspace (read-only original
PR103 journal; fresh mode-700 private directory):

    export PYTHONPATH=. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    R=research/2027-01-01-multihop-topic-coverage
    python "$R/judge_contexts.py" --data "$LOCOMO_JSON" --audit "$AUDIT_JSON" --model-dir "$POTION_DIR" --out "$SCRATCH/topic-judge"
    python "$R/judge_score.py" --contexts "$SCRATCH/topic-judge/contexts.private.jsonl" --out "$SCRATCH/topic-mock" --provider mock
    python "$R/judge_preflight.py" --contexts "$SCRATCH/topic-judge/contexts.private.jsonl" --prior-journal "$PR103_PRIVATE_REQUESTS" --price-in "$VERIFIED_INPUT_RATE" --price-out "$VERIFIED_OUTPUT_RATE"

Reproduce and compare baseline/context digests against PR103 published
metrics. If the journal cannot be found or exact keys do not match, stop
and report; do not silently repeat paid baseline. Verify tiktoken local
cache and current prices in execution workspace, calculate padded cost
using the preflight, request owner approval of explicit cap. Historical
PR103 live run cost $0.399 across two arms. With baseline reuse, at most
272 candidate reader requests should be new (10 candidates exactly
matching prior baseline), and at most 272 new judges if all baseline
request keys are reusable. Other exact judge prompts may also match.
Prior actual reader/judge model gpt-4o-mini-2024-07-18; the runner refuses
to continue if actual returned snapshot differs. Proposed starting cap
$0.35 with exact prior journal reuse, contingent on actual preflight
and explicit approval; do not spend if estimate exceeds approval.

    # Run only after explicit owner approval of this cost ceiling:
    python "$R/judge_score.py" --contexts "$SCRATCH/topic-judge/contexts.private.jsonl" --out "$SCRATCH/topic-paid" --provider openai --prior-journal "$PR103_PRIVATE_REQUESTS" --price-in "$VERIFIED_INPUT_RATE" --price-out "$VERIFIED_OUTPUT_RATE" --max-usd "$APPROVED_CAP" --approved-paid-run

Use same gpt-4o-mini reader and judge, temperature 0, canonical
prompts/JSON judge and token F1, 256 completion-token cap, no automatic
retries. Report full-category 282 paired J/F1 and evaluation conversations
3..9 separately, conversation-cluster 95% interval and transitions,
candidate/packing/wrong-with-full-evidence taxonomy, actual costs and
reused vs fresh calls. Predefined QA gate: evaluation-partition J at least
+3 pp and nonnegative full-cohort J and F1, no unresolved/invalid calls.
Do not infer overall LoCoMo J from multi-hop alone; fresh-domain and
non-multi-hop QA validation required before any runtime promotion.
The client-side spend reserve is not a provider-enforced cap. Keep source data, contexts, responses, credentials and request journals private.
