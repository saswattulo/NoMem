# Query-aware evidence organization — frozen offline protocol

Freeze before any new corpus metrics. Scope: research-only, no API, no
runtime/default changes. Use PR109's frozen subject-union retrieval as
the primary context. Control is the exact same context in native order.
Do not change message membership, role, text, source ID, conflict flags,
or working-window order. Reorder only fully traced archival blocks,
never state/card/core or recent chat turns. Preserve the 4K ApproxCounter
count exactly. The earlier paid protocol used guard off; no production
guard-off recommendation.

Arms: native; global chronology; stable speaker grouping; speaker-grouped
chronology; query-aware stable grouping; query-aware group chronology
(primary). Explicit single-subject plural/list requests route to group
chronology (stable grouping in the ablation); explicit count requests
route to chronological order; comparisons/cross-speaker, uncertain
relations, duration/quantity, or unknown subjects leave native order.
Do not use QA category, gold, or judge outcomes in routing. Both routed
arms share identical classifier. No labels or count hints inserted into
reader prompt. Native order is fallback on tracing or budget failure;
fail loudly on actual membership/byte/role difference. Grouping is
stable by first observed speaker, target group first only when the
query unambiguously names one known speaker. Unknown speakers remain
in a stable separate group. Chronology uses source timestamp and ID.

Primary offline metric: paired number of non-evidence blocks between
first and last included evidence (span minus number of evidence gaps)
for cases with at least two mapped included source IDs. Report complete
evidence subset separately, rank and mean all-pairs distance. Lower
proximity gap is not proof of better model answers. Cohort: existing
LoCoMo 282 canonical category-1 candidate contexts and same seeded
non-multi-hop control sampling as PR109. Use full source ID trace
rather than string matching. Verify all canonical context digests
against local PR109 artifacts; report mismatches. Historical corpus,
not an independent holdout for QA. Report all categories/route counts,
including no-op and adverse cases, and distinct invariant checks.

Separate synthetic evaluation: generate fixed seeded, previously unused
invented cases using routing templates, varied source dates, multiple
speakers, distractors with overlapping topic words, and intentionally
cross-speaker evidence. Test routing accuracy by category with native
fallback favored on ambiguous queries; evaluate structural proximity
and chronological inversion counts, preserving all blocks. These are
constructed controls, not independent real-world QA.

Distinct-event research is separate and non-destructive. Compare exact
surface repetition links, explicit event-ID links, and optional weak
same-day/surface links. Strong links require explicit event key and
scope; disallow conflicting explicit dates, polarity or multiple IDs.
Never infer event count from number of mentions, a date alone, or
an unverified merge. Evaluate pairwise precision, recall and abstentions
on separate synthetic fixture families (repeated mentions of same
event, repeated identical activity on distinct dates, same day distinct
events, planned/cancelled/negated, cross-speaker references, missing IDs,
ambiguous relations). Weak links are diagnostics only; no count/advice
or deduplication in returned context. Report real-corpus traceability,
not real event-identity accuracy.

Offline gate: zero observed invariants violations, >=95% exact routing
for explicit synthetic classes and 100% native fallback for intentionally
ambiguous/relational controls (if primary router misses, report; no
post-hoc tuning on evaluation fixtures), at least 20% reduction in
median evidence gap in activated complete multi-hop subset, <5% of
cross-entity/ambiguous controls changed by routed arm, no worse evidence
membership. No combining arms by measured QA labels. Event identity
strong link precision >=98% on synthetic pairs, no destructive merge
or inferred count; recall recorded. No paid run. For future independent
paired QA, freeze same reader/judge (canonical LoCoMo protocol), require
>=3 pp judged multi-hop improvement, nonnegative F1, no material
non-multi-hop regression and separate performance/production review.
