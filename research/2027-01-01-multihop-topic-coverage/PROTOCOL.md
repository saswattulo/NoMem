# Offline multi-evidence retrieval: speaker-conditioned topic coverage
Frozen before execution (2027-01-01). Research-only, no defaults, no API calls.

Hypothesis: explicit speaker names can dominate lexical and vector retrieval;
ranking by the remainder of the question over each mentioned speaker's own
turns can recover distinct topical evidence, particularly for enumeration
and comparisons. Time and semantic diversity might improve packing without
an arbitrary third hop. This does not solve unrestricted implicit coreference
or prove logical multi-hop reasoning.

Arms: native release (guard off, ApproxCounter 4K, K/pool 200, auto archival,
Potion base 8M); subject-conditioned candidate union with native packing;
identical candidate union with topic coverage packing order. The original
question still feeds the native retriever; auxiliary ranking uses only
query and immutable transcript text, speaker prefixes and timestamps.
The original first 40 candidates are protected when injecting up to 32
topic candidates. Coverage preserves first five, interleaves up to 16
topical candidates with other results, then falls back to native order.
Same 200 cap; native token accounting and rendering. No categories or labels
in scoring. Conversation-scoped index is research-only, not production.
Cached line rendering shared by all arms; pack times are experimental, not
native latency.

Cohort: pinned LoCoMo and prior audit hashes, all eligible category 1
questions with complete audited mappings; skip WRONG_GOLD/no evidence/
unmapped source IDs. Seeded four per other category per conversation as
non-multi-hop controls. Development groups 0,1,2; remaining groups 3..9
evaluation partition held out from this experiment, not a fresh dataset:
previous NoMem research already measured this entire corpus. Same
algorithm parameters frozen for all seven. Do not tune on evaluation
partition. Primary metric full evidence packed, secondary macro recall,
R@200, candidate-vs-packing taxonomy, tokens; conversation-cluster
bootstrap, exploratory. Candidate must gain >=5 pp complete evidence,
nonnegative macro recall and R@200, <=2 pp control macro recall regression,
zero observed isolation/count budget violations to justify proposing
a separate paid reader/judge test. Fail if no improvement; do not use
judge/API unless owner approves spend. All retrieved/packed evidence IDs
from source and native logs; no raw questions, answers, contexts, speaker
names, or raw messages persisted. No claim of actual model token budget
or QA accuracy from ApproxCounter metrics.
