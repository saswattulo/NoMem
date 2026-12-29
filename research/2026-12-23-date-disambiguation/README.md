---
date: 2026-12-23
area: retrieval
status: tried
related:
  - PR #83
  - PR #84
  - research/2026-12-21-locomo-budget-qa-sweep.md
summary: Date provenance in 4K contexts; explicit source/reference labels preserve retrieval coverage while working-memory timestamps cover three otherwise unstamped temporal evidence occurrences. Reader QA not yet tested.
---

# Experiment 2 — date provenance and temporal disambiguation

## Why
Previous 4K temporal anchor selection/ordering (PR #84) barely changed
evidence recall; the paid 4K J is substantially below offline temporal
evidence recall. The native archival renderer shows a message date and
relative-date annotations but does not explicitly distinguish their roles;
native working turns are verbatim and unstamped. Test presentation rather
than retrieve deeper or increase the context budget.

Example (synthetic), for a message said May 8:
- Baseline archived: [8 May 2023] I visited yesterday (7 May 2023).
- Proposed archived: [8 May 2023] I visited yesterday (ref: 7 May 2023).
  The header identifies bracketed dates as message dates and ref as a
  resolved expression, not proof an event occurred.
- Proposed working: [said 2023-05-08] I visited yesterday (ref: 7 May 2023).

This changes no parser rules or event inference. Do not label an arbitrary
resolved time as the event date, assume a plan happened, or resolve
event-relative expressions with no known anchor.

## Method
Verified Python module blobs and LoCoMo ingest/text harness against main
`228ad5a5a74cf2a5478aae30236d1a1e3d4438e7`. Same 4K/K200/pool200 native
configuration (auto archival, max .9, rank packing, ApproxCounter, UTC,
captions on, in-memory SQLite). Cached local Potion-base-8M implementation
as in PR #84, not official Model2Vec (unavailable here). Dataset SHA-256:
`79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`.
Weights SHA-256
`f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2`.
Tokenizer SHA-256
`e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50`.

Four research-only arms:
- base: unmodified native rendering.
- source: explanatory archival header and explicit ref: labels on
  relative expressions already resolved by native rendering.
- working: timestamp and ref: labels on recent working turns.
- combined: both.

Gate from question only: asks_when or explicit duration/age request
(how long, how many days/weeks/months/years/hours, how old).
305/1,531 questions gated, 274/320 temporal. Non-gated base results reused
by construction. No category or gold fields in policy. Label overhead is
counted natively when determining archival/working allocation. Working
turns are copied, not modified in store; the exclusion probe and actual
fill see identical cost. No production change.

Evaluation: 1,531 questions with resolvable gold evidence (320 temporal),
same stricter evidence denominator as earlier research, not the 1,540 paid
QA questions. 2,446 independently built contexts (1,531 + 3×305). All
passed the 4,000 ApproxCounter token cap, exact independent recount,
and no retrieved/working ID overlap. Rotate order on gated queries.
Evidence recall uses exact raw, native-dated or ref-labelled gold-turn
substring; direct-ID recall checked separately. Source-date coverage is
per-question fraction of gold IDs selected into date-stamped archival or
working tiers, not a reader accuracy score. Relative-ref visibility
counts direct gold turn occurrences whose entire dated/marked content is
in context. Gold counts are question-turn pairs, not unique historical
messages. A source-date mismatch is a parsed reference range not
containing the message timestamp, not a confirmed event-date error.
Paired 10,000-replicate conversation-cluster bootstrap, seed 20261223;
exploratory intervals with 10 clusters, not adjusted for multiple tests.

## Results
| Policy | Overall evidence | Temporal evidence | Temporal all-evidence | Temporal source-date coverage | Gated p50 build ms |
|---|---:|---:|---:|---:|---:|
| Base | 90.53% | 95.49% | 92.81% | 94.56% | 87.91 |
| Source | 90.56% | 95.65% | 93.13% | 94.71% | 93.29 |
| Working | 90.53% | 95.49% | 92.81% | 95.49% | 91.81 |
| Combined | 90.56% | 95.65% | 93.13% | 95.65% | 96.93 |

Source/combined each improve evidence coverage on one temporal question,
zero worsened, 319 unchanged (+0.156 pp; exploratory CI [0.00, 0.51]).
This is a side effect of changing counted packing cost, not a temporal
reasoning result. Working does not change evidence coverage. Combined
improves temporal source-date coverage on four questions (+1.094 pp,
CI [0.00, 2.63]); mean context tokens 3,973 vs 3,970 baseline.
Timing under concurrency is descriptive, not service latency.

Temporal ambiguity audit:
- 374 gold question-turn pairs; 275 contain a parsed relative expression.
- 273/374 (73.0%) contain at least one parsed time range outside the message
  timestamp; 8 contain multiple distinct parsed ranges.
- Base selected 267 of the relative-date pairs; 266 show a resolved label.
  Source explicitly marks 233; combined marks 234 and displays 267 resolved
  labels. The remaining cases include ungated queries.
- Base selects just three temporal gold turn occurrences in working memory
  without source dates; working/combined stamp all three. This limits the
  potential direct evidence benefit of modifying working memory.

No claim of higher J, better date accuracy, or proven causal explanation
for 8K regression. This is an evidence/format audit only. The parser can
be wrong or ambiguous and gold labels can be incomplete. LoCoMo is already
used for tuning.

## Decision and paid pilot handoff
Prefer source-only for the first reader test: low complexity, 233 explicit
temporal reference labels, no observed loss of evidence coverage, less
latency than combined. Existing parsed labels are not new information;
the hypothesis is that the reader interprets them more reliably when
their provenance is explicit. Working labels are a secondary option
given only three affected temporal gold occurrences. Do not ship a new
preset before actual QA.

Use official Model2Vec and the same pinned GPT-4o-mini reader and judge,
temperature and prompts as the historical sweep. Export only questions
under the gate with changed contexts, preserving exact question IDs
and base/variant pairs. It includes all categories and answerable
questions (without the evidence filter); the changed subset is expected
to comprise about 305 questions. Use the old cache only for exact
matching prompts; verify the paid sweep's archival configuration before
treating existing baseline rows as comparable. If none match, run a
paired baseline only for changed questions, not the full four-arm
benchmark. Evaluate changed-subset J and category-wise J, with question
paired transitions and conversation-cluster bootstrap; don't extrapolate
to a new full-set J without a matching full-set baseline. Stop on quota
or billing errors. This environment lacks OPENAI_API_KEY; no live call
was made and the reader experiment is pending.

Export command (outputs contain raw private context; do not commit):
```sh
DIR=research/2026-12-23-date-disambiguation
python "$DIR/prepare_qa.py" --data benchmarks/data/locomo10.json \
  --model "$MODEL" --mode source --out /tmp/date-source-pairs.jsonl
```
The pairs are compatible with qa_bench.answer_and_judge(records, answerer,
judge, workers, batch) and its existing cache and prompts. Use the
canonical pinned GPT-4o-mini model for both LLM instances; confirm cost
and run a small representative pilot before all changed pairs.
Source/working/combined may be selected explicitly; export itself never
calls a model API.

## Reproduction and tests
```sh
export TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
DIR=research/2026-12-23-date-disambiguation
python "$DIR/experiment.py" --data benchmarks/data/locomo10.json \
  --model "$MODEL" --local --workers 6 --out /tmp/date-rows.json
python "$DIR/analyze.py" /tmp/date-rows.json "$DIR/summary.json"
```
Omit --local for official SDK. Verified synthetic date-label semantics
(yesterday, ambiguous two days later), unchanged non-gated context,
unchanged stored text, budget recount, one-conversation smoke, full-run
invariants and two-question changed-pair export. Python compilation
passed; pytest missing. Only scripts and aggregate summary tracked.
Zero LLM API requests or production changes.
