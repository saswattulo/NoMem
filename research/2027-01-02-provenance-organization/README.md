---
date: 2027-01-02
author: Saswat Tulo
status: research only; failed structural gate
related: [109, 110]
---

# Provenance-aware organization and quantitative evidence applicability

**Decision:** do not promote origin grouping, role-first grouping or numeric
mention extraction. Keep native ranking/order for general conversational
memory. The prior LoCoMo stable speaker-grouping result remains a
dataset-specific hypothesis, not a general ordering policy. No paid QA
recommended for this candidate. No production changes.

## 1. Independent structural transfer

The [initial protocol](PROTOCOL.md) was frozen before the dataset eligibility
scan. Of 366 eligible questions after exclusion of 104 distinct questions
in the three prior local research runs, only one activates the strict
self-list route; none of the 84 remaining multi-session questions do.
Inspecting question syntax alone revealed a different quantitative focus.
A [separate amended protocol](PROTOCOL_V2.md) was frozen before any
retrieval/evidence scoring: explicit quantitative first-person queries,
with comparison/ambiguous fallback. Of 366 eligible questions, 141 match
quantitative, one self-list, 224 fallback; 67 eligible active multi-session.

Fresh selected cohort: 40 quantitative multi-session and 20 fallback
controls (10 multi-session, five temporal-reasoning, two single-session
user, two single-session assistant, one preference). Disjoint from the
known 24 iterative-retrieval, 40 retrieval-matrix, 40 fit-aware-packing
questions. This is an independent *structural* sample relative to those
known cohorts, not a claim this public benchmark has never previously
been used. No new reader or judge calls.

Runtime based on release e084817b0b43c5903451e8b5cf1ad8fd97deef57,
guard off, 4K ApproxCounter, deep retrieval K/pool=200, auto archival,
local Potion base 8M and question-date clock. SHA256 pins and sample IDs
in [manifest](manifest.json). Trusted author comes from stored role;
origin and turn index from source dataset provenance at ingest, not
from text. There is no trusted semantic subject metadata in LongMemEval.
Subject-targeted ordering is synthetic-only and falls back to origin
grouping on real data. Source conversations are kept in the benchmark's
single authorized NoMem session, not treated as access-control scopes.
One actual search/context build per question; seven permutations, 420
arm evaluations. Archived blocks traced directly from final native
renderer and permuted intact; no changed source IDs, roles, conflict
notes, text, tokens or working message order. Token counts verified
against ApproxCounter, <=4000; zero observed invariant violations.
This is not exact model tokenizer, guarded-runtime, concurrent cross-
tenant or production latency qualification.

Baseline candidate recall on 40 quantitative questions: 98.125%.
Packed macro context recall: 88.04%; all evidence packed in 31/40.
Overall all 60: 88.69% context recall; 48/60 complete. Reordering alone
does not change any of these coverage values.

| Ordering (31 complete quantitative contexts) | Median gap | Median non-gold block token-weight gap | Closer / farther / tied | Median within-source adjacent user–assistant distance |
|---|---:|---:|---:|---:|
| Native | 1 | 70 | 0 / 0 / 31 | 4.60 |
| Role-first | 1 | 45 | 10 / 0 / 21 | 10.89 |
| Stable origin (routed primary) | 5 | 1063 | 2 / 25 / 4 | 1.75 |
| Origin then turn | 6 | 1242 | 1 / 25 / 5 | 1.00 |
| Protected head4 | 1 | 70 | 2 / 3 / 26 | 3.00 |

Gap counts intervening non-gold blocks between first and last gold in
archival + working sequence. Token-weight gap sums approximate per-block
message weights, not exact model token offsets; working weights use
raw text. Adjacent user–assistant distance summarizes packed original
adjacent pairs within each source, then median across questions. It is
not a correctness metric. All 31 complete cases have multiple gold
source sessions: 23 have two, seven have three and one has five. Native
already places first gold at rank zero in 19/31, and in 20/31 the gap
is at most one. Grouping extra turns from the same source can interpose
irrelevant/supporting text between the separate sources required for
aggregation. Role-first is not a safe semantic-subject rule: all 109
annotated gold turns of the quantitative cohort are user-role in this
sample, which favors it, but it separates paired assistant context.
The role-only median gap did not improve, and its paired-turn distance
more than doubled. No routing based on this post hoc observation.

Primary gate: sample >=12 pass (31); >=20% median gap reduction fail
(1 -> 5, 400% increase); median first rank non-regression pass (0 -> 0);
control fallback pass (20/20 byte-identical native); invariant checks
pass (420/420). Mean paired gap delta bootstrap 95% interval
[+2.29, +4.06] blocks (question-level resampling; exploratory for this
selected sample). No candidate promoted. The complete-case restriction
is a structural diagnostic, not an accuracy estimate; incomplete cases
remain in all-case [aggregate results](summary.json) and can be examined
separately in [numeric-only rows](rows.jsonl).

## 2. Quantitative mention extraction (not count inference)

See [protocol](QUANT_PROTOCOL.md). A narrow anchored completed self-
report grammar recognizes only explicit amounts in supported units and
actions, returning source spans and Decimal values. An alternative
sentence-local variant tests the coverage/precision tradeoff. Neither
asserts event identity, semantic subject, completeness, truth, or total;
no cross-turn deduplication or arithmetic result. User role is necessary,
not sufficient to guarantee real-world fact truth. Do not expose
unverified spans as trusted structured ledger observations.

| Mode | Author-constructed fixtures | Precision | Recall | Questions with qualifying gold mention (40 quantitative) |
|---|---:|---:|---:|---:|
| Whole message | 1200 | 100% (120 TP, 0 FP) | 50% | 0 |
| Sentence local | 1200 | 40% (240 TP, 360 FP) | 100% | 0 |

960 authored negative fixtures; 240 positive. Sentence-local matching
is fooled by fictional, retracted and role-play statements even when
the isolated sentence is grammatical. Strict grammar loses positive
multi-sentence reports. Both miss the frozen >=98% precision and >=70%
recall combined gate. Both return zero qualifying spans on all 109
turn-labelled evidence occurrences in the real quantitative cohort.
This only tests applicability of the grammar, not precision on real
data or correctness of gold. Synthetic families are templated, not
independent human annotations. Broadening a parser without obtaining
verified identity and completeness is not a sound next counting step.
Retain PR110's explicit optional event ledger as a synthetic research
direction rather than deriving authoritative occurrence IDs/counts.
[Aggregate mention results](quant-summary.json). Ten unit tests passed.

## 3. Next direction

This cross-benchmark transfer did not justify another paid run.
LoCoMo speaker grouping moved same-speaker facts together; LongMemEval
quantitative reasoning usually spans different source sessions, and
native retrieval rank is a substantially better evidence arrangement
in this cohort. Preserve native rank unless independently qualified
routing establishes a specific benefit. Investigate *query-conditioned
evidence coverage and reader aggregation* rather than global grouping.
For counting, investigate source-authoritative structured event and
quantity metadata; for existing free-text archives keep exact count
inference with the reader, with source traceability and explicit
uncertainty. A future reader-side aggregation protocol should compare
the same evidence set and 4K budget on fresh independent questions
using the same LoCoMo-style judge, only with explicit spending approval.
Keep the +3 pp judged gate and no material control regression.

## Reproduction

Use stacked PR110 code and pinned local model/data artifacts from earlier
research. Supply the prior three numeric rows files from their respective
research branches (hashes in manifest); do not commit source dataset.

    export PYTHONPATH=. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    R=research/2027-01-02-provenance-organization
    python "$R/test_research.py"
    python "$R/run.py" --data "$LME_JSON" --model "$POTION_DIR" --out "$SCRATCH/provenance" --workers 5 --prior "$PRIOR_ITERATIVE_ROWS_GZ" "$PRIOR_MATRIX_ROWS_GZ" "$PRIOR_FIT_ROWS_JSONL"
    python "$R/quant_experiment.py" --manifest "$SCRATCH/provenance/manifest.json" --data "$LME_JSON" --out "$SCRATCH/provenance/quant-summary.json"

The public per-question numeric rows are sorted by ID/arm; timing fields
are diagnostic and need not reproduce exactly. No raw questions, answers,
source messages, private artifacts or API credentials in the changes.
API cost $0.00. No production merges or default changes.
