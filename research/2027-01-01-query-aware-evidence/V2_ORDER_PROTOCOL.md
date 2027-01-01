# Exploratory v2 order ablation (frozen after v1 real and synthetic results)

The predeclared v1 primary failed. V1 revealed chronological ordering on
count queries widened evidence gap and moved first evidence later; the
secondary stable speaker routing was more promising. V2 directive router
passed constructed template controls but still requires corpus testing.
This is explicit diagnostic reuse of previously seen LoCoMo, not new
held-out QA or gate rescue. Baseline is identical archived content in
native order; preserve working window, token count, provenance, scope.
All v2 strategies fallback native for native/relational/ambiguous routes.
Independent event-link results remain separate (do not merge or count).

Arms:
- native
- v2_safe (primary): target-speaker-first stable grouping for aggregation,
  native for count.
- v2_count_group: same aggregation, also target-first stable for count.
- v2_count_chrono: same aggregation, target-first chronological group
  order for count, not global chronology.
- v2_head4: for aggregation only, protect first four native archival
  blocks, then target-first stable grouping; count native.

Report paired complete activated (and aggregation/count separately),
non-multi-hop controls, first evidence position, all-pairs span, latency
diagnostic and exact invariants. Interpret first evidence position
alongside gap: grouping can push relevant content into middle/tail.
For a hypothetical future candidate require >=20% median gap improvement
in traceable complete aggregation, no adverse median rank shift, exact
membership, 100% native on count and relational/ambiguous controls.
This cannot establish actual QA benefit; no more paid benchmarks here.
