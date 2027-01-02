# Frozen protocol — 2027-01-02
Research only; no paid calls, runtime changes or QA claims.
Question syntax is routed before evidence labels are inspected. The author
role is trusted only as an author, never as the semantic subject. Original
source conversation identity and turn index are trusted ingest provenance;
they are supplied externally, not guessed from text. Explicit trusted
subject is optional; LME does not supply it, so the subject arm safely
falls back to origin grouping. Neither origin, author nor subject labels
are inserted into rendered context.

Dataset: pinned LongMemEval-S cleaned SHA256 from prior research.
Exclude all IDs in local iterative-retrieval, retrieval-matrix and
fit-aware-packing result rows (104 prior distinct questions expected).
Exclude abstentions and no-turn-label cases. Select without looking at
retrieval outcomes: sort by ID, seeded 20270102 sample up to 36 routed
self-list questions, plus 24 native-routed controls stratified by
multi-session (12) vs other types (12). A route need not imply true
aggregation; report selection and question-type distribution. This is a
fresh cohort relative to the three known prior research samples, not a
claim it has never appeared in repository-wide benchmarks.

Native 4K deep retrieval, Pool/K=200, ApproxCounter, guard off, Potion
pinned, frozen question date, one retrieval and native context per
question. Reorder only intact archived render blocks. Preserve working
order, core/state, source bytes, IDs, role, conflict notes, count, scope
and candidate set. No variants alter retrieval or token budget. Capture
exact final native block; trace IDs against ingest map. Count verified
for each permutation. No-op must match native. Native role grouping,
unconditional origin grouping and within-origin chronological turn
order are diagnostic arms. Primary = route-safe stable source-origin
grouping; secondary = keep head four then group tail. Explicit subject
arm is a synthetic capability control; on LME it equals primary.
Primary structural advancement gate: at least 12 routed contexts with
all evidence packed and >=2 gold blocks, >=20% reduction in median
intervening non-gold blocks (native median >0), no increase in median
first evidence rank by more than 1, no change in fallback contexts,
all invariants pass. Also report token-gap and first-token offsets,
session evidence coverage, user/assistant adjacent-turn separation,
paired improves/regresses/ties and question-level bootstrap intervals.
If underpowered or gate fails keep research only. Structural gate is
not QA; +3pp independent judged improvement still required. All arms
evaluated on same questions, no post hoc selection of winner. No
production defaults changed. ApproxCounter not exact model-token
qualification. Synthetic route tests and separate event extraction
tests cannot establish real-world accuracy.
