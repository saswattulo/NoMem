# Fit-aware archival packing: frozen offline protocol

Motivation: PR #102 found evidence lost between candidate retrieval and packing.
Previous cost, query-cover and novelty ordering methods prioritized a static list;
this candidate conditions its priority on *actually admitted* memories, so a
large skipped chunk cannot incorrectly mark a query facet as covered.

Base runtime: e084817b0b43c5903451e8b5cf1ad8fd97deef57. Research-only hooks,
no default changes. Compare native rank vs accepted-set-aware order. Freeze
formula before examining any paired outcomes: native first three; rank positions
4–80 prioritized by (1 + 1.5 * normalized newly covered candidate-IDF query terms)
 / (8 + zero-based rank) / (1 + 2 * max admitted lexical Jaccard), Jaccard only
>=0.60 with >=8 content terms and matching role/session/numeric/negation/date
signatures. Remaining candidates stay in native rank. The priority is recalculated
after native admission (and reset for each window settling pass). No dropping,
compression or injected source text; native exact counted block admission, stretch
rules, display order and decision logs remain. Surface baseline and candidate
over the same frozen native search; use the same line cache on both, timings
packing-only, not production latency. No extra search, no LLM reader or judge.

Real data: pinned LongMemEval-S cleaned dataset, held-out relative to *both*
Dec 31 iterative and matrix LME cohorts. Fixed seed 20270101; randomly select
20 multi-session and 20 other answerable items, excluding previously tested IDs
and items with no message-level has_answer annotation. 4K/K200 auto archival,
Potion, ApproxCounter (same as old conversational runs). Count all evidence
messages, complete evidence and candidate-conditional packing misses, paired
bootstrap over independent questions, report categories. Threshold: gain >=2pp
macro packed recall AND positive 95% paired interval, no complete-evidence
decline, no violations. If not passed, don't ship. Separate controlled generated
document fixtures (no claims of real-domain performance) exercise mixed evidence,
repetitive distractors, large non-fitting high-rank hits and numeric/negation
changes. No calibration or test-driven tuning; diagnostic fixtures not selection
criteria. Real ContractNLI/FinanceBench inputs and exact local tokenizer unavailable
here; replay #102 must be performed separately. No paid usage.
