---
date: 2027-01-01
author: Saswat Tulo
status: research only; no judged validation
related: [103, 109]
---

# Query-aware organization and distinct-event counting

**Decision:** keep production defaults and PR109 unchanged. Park the
predeclared v1 primary and all free-text event-counting ideas. Stable
speaker grouping for explicit single-subject aggregation, with native
count/relational/ambiguous fallback (v2_safe), is a useful candidate for
future independent paired QA, not a proven accuracy improvement.
An optional structured event ledger has strong synthetic correctness
when a trusted integrator supplies identities and complete scope; never
derive counts from free-text mentions or assume such coverage exists.

## Scope and invariant qualification

We replayed previously benchmarked LoCoMo, not a fresh external QA cohort.
282 canonical multi-hop questions and 116 seeded non-multi-hop questions
per retrieval policy, two policies (release/native and PR109 subject
union). 796 native candidate context builds per experiment, 1,592 total.
V1 six order arms (4,776); v2 five (3,980); 8,756 arm evaluations.
All 564 canonical text digests matched the local PR109 prepared corpus
in each replay (1,128 hash comparisons total). That corpus is the earlier
local preparation; the separate live judge journal is not available here.
Question/evidence eligibility matches PR109 (281 fully mapped; one
canonical question retained without evidence scoring). Each final native
archival render was traced to IDs and its complete rendered lines; original
source blocks were permuted intact, without rewriting text, labels,
conflicts, roles, state cards or working-window order. Counted budget
identical to original on every arm; zero observed budget/scope violations.
Protocol is guard-off, ApproxCounter 4K, K/pool 200, auto archival, local
Potion base 8M; matches earlier research only, not production advice. Exact
tiktoken not locally installed. No claim of exact model token count,
production concurrency qualification or true end-to-end latency.
Python 3.12.16, NumPy 2.6.0, model2vec 0.13.0, tokenizers 0.23.3,
UTC, single BLAS thread; source and artifact hashes in prior PR109 and run.py.
An initial reporting-only duplicate-key error was corrected before the
first successful output; no algorithm or frozen thresholds changed.
Nine invented-fixture tests passed. API expenditure $0.

## Stage 1: ordering and routing

Frozen [protocol](PROTOCOL.md), [v1 summary](ordering-v1-summary.json).
Primary was query-aware group chronology, not stable grouping.
On PR109 subject-union contexts, among 91 traceable complete
aggregation/count-routed cases, median evidence gap was 17 native,
15 primary (11.8% reduction; missed 20% gate), 13 stable routed (23.5%).
The original primary also failed the 95% aggregation routing gate:
96/112 aggregation, 96/96 count, 96/96 relation fallback, 112/112 ambiguous
fallback on 416 constructed questions. No production promotion.
Chronological ordering widens gap for many count and aggregation
queries; it moves first evidence later. The previously reported 50-case
trace is superseded as structural measurement by exact source tracing;
no relationship to judged correctness inferred from proximity alone.

## Stage 2: exploratory v2

[V2 directive/event protocol](V2_PROTOCOL.md) and
[v2 ordering protocol](V2_ORDER_PROTOCOL.md) explicitly frozen after
v1 diagnosis, not a predeclared holdout. V2 uses conservative noun
phrase directives, names from the transcript's recorded speaker labels
only; no category/gold in routing. New constructed template families:
272/272 routing checks passed (96 aggregation, 48 count, 48 relational,
80 ambiguous), compared with 208/272 v1. Templates are authored, not
human-independent real questions. Real LoCoMo routing unchanged by v2:
135 single-subject aggregation, 24 count, 123 fallback, 11/116
non-multi-hop controls activated (9/116 changed by primary, no judgment).
The topic organizer does not touch recent working turns.

| PR109 complete aggregation, 75 traceable | Median gap | Median first pos (0-based) | Closer/farther |
|---|---:|---:|---:|
| Native | 17 | 2 | 0/0 |
| Global chronology (v1) | 27 | 16 | see v1 |
| Speaker-grouped chronology (v1) | 15 | 26 | see v1 |
| v2_safe (same stable target grouping) | 10 | 1 | 69/2 |
| v2_head4 | 12 | 2 | 64/2 |

A gap is non-evidence blocks between first and last included gold, not
token distance. On 48 evaluation-conversation traceable complete
aggregation questions (historical, not fresh), 14.5 -> 9.5 median gap;
43 improved, 2 worsened, 3 tied. Paired conversation-cluster bootstrap
is exploratory; see [paired summary](paired-gap-summary.json). No
claims of statistical QA accuracy. On unmodified native retrieval
66 complete aggregation cases: 15 -> 9 median; 60 closer, 2 farther.
Primary group ordering, not retrieval expansion, explains this structural
difference. Subject-union control median gap 6 -> 5 with 19 traceable.
The independent real QA gate remains open.

Count-only (20 traceable candidate cases, complete or incomplete) gap
20 native -> 24 globally chronological -> 9.5 targeted stable group ->
14.5 targeted group chronology. Stable grouping does not prove a count
is correct; the selected v2_safe leaves count native. Counting is
better handled separately. v2_scope fallback unaltered by design
(123/282 multi-hop queries). Full v2 [summary](ordering-v2-summary.json).
Order-overhead measurement includes Python permutations and no-op
validations only; not a deployed service latency number.

## Stage 3: free-text distinct event identity fails

96 first-round synthetic event fixtures, 208 candidate pairs.
Exact same-surface links: precision 20%, recall 14.3%; explicit-ID
links 75% precision, 42.9% recall; same-date surface links 50%
precision, 14.3% recall. All methods can incorrectly merge repeated
events; no count inference and no removal of messages.
New 88-fixture families: explicit-ID v1 precision 71.4%, recall 71.4%;
v2 global ambiguity/contradiction guard precision 66.7%, recall 28.6%.
V2 reduces false positives 16 -> 8 but discards many correct links.
Inherently ambiguous ID reuse without trusted issuer metadata remains
unresolved. Both fail >=98% high-precision gate. Do not use these for
counting or event merges. In 24 multi-hop count requests plus two
count-control requests on PR109 retrieval, 2,429 context message
occurrences checked; zero explicit event-ID mentions matching the
narrow pattern. This is a traceability count, not event recall.
See [v1 synthetic](synthetic-summary.json) and [v2 synthetic](v2-summary.json).

## Stage 4: structured event ledger (optional future integration)

Synthetic-only: trusted source namespace + occurrence ID, explicit
subject/kind and authoritative revision, completed/planned/cancelled
states, scope and completeness declaration. Preserve observations,
count only current completed occurrences; abstain from exact count
when coverage is undeclared or a relevant identity/status is ambiguous.
No generative model or free-text event extraction. 9,324 observations
over 120 randomized fully identified cases, all exact; 360 ambiguity
cases and 120 incomplete coverage cases all abstained. Sentinel data
outside allowed sessions/users, wrong subject and wrong kind are not
counted. No production service claim; source schema supplied by
integrator is assumed trustworthy. Status definition is current
completed occurrences, not arbitrary historical event semantics.

## Stage 5: independent benchmark applicability

Read only question metadata from pinned LongMemEval-S cleaned
(d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442).
No retrieval or QA rerun. All 500 questions safely fallback because
the benchmark has user/assistant roles, not trusted named-speaker
prefixes. 481 explicit first-person cues; 180 explicit count cues
(overlap possible; keyword cue is not human-validated question type).
This is evidence that speaker-label routing is not domain-agnostic.
Do not extrapolate LoCoMo organization gains to unconstrained agent
memory. Next local direction: trusted role/subject metadata and
domain-independent evidence groups, not guessing names from colon
headings. [Applicability results](applicability-summary.json).

## Reproduction

Checkout the stacked research branch on PR109, with pinned release
runtime. Use the exact offline artifact hashes and local dependencies
from PR109; no API calls, no raw data in git.

    export PYTHONPATH=. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    R=research/2027-01-01-query-aware-evidence
    P=research/2027-01-01-multihop-topic-coverage
    # Only if the local PR109 prepared contexts are unavailable:
    python "$P/judge_contexts.py" --data "$LOCOMO_JSON" --audit "$AUDIT_JSON" --model-dir "$POTION_DIR" --out "$SCRATCH/topic-judge"
    python "$R/test_experiments.py"
    python "$R/run.py" --data "$LOCOMO_JSON" --audit "$AUDIT_JSON" --model "$POTION_DIR" --prior-contexts "$SCRATCH/topic-judge/contexts.private.jsonl" --out "$SCRATCH/order-v1" --workers 5
    python "$R/synthetic.py" --out "$SCRATCH/synthetic-v1.json"
    python "$R/v2_synthetic.py" --out "$SCRATCH/synthetic-v2.json"
    python "$R/run_v2.py" --data "$LOCOMO_JSON" --audit "$AUDIT_JSON" --model "$POTION_DIR" --prior-contexts "$SCRATCH/topic-judge/contexts.private.jsonl" --out "$SCRATCH/order-v2" --workers 5
    python "$R/paired.py" --root "$SCRATCH/order-v2" --out "$SCRATCH/paired-gap.json"
    python "$R/ledger_experiment.py" --out "$SCRATCH/ledger.json"
    python "$R/applicability.py" --data "$LME_JSON" --out "$SCRATCH/applicability.json"

All reader/judge runs are still pending independent validation and
explicit paid approval. No old benchmark QA reruns. Retain prior
+3 pp judged gate, no material control regression, 4K, exact production
scope/token testing, and no additional generative dependency.
