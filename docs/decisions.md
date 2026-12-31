# Decision log

Why NoMem is the way it is. One entry per decision, newest first within each
section, with the date and the reason. Add an entry in the same pull request
as the change; if a decision is reversed, add a new entry rather than editing
the old one. For what changed in each release see the
[changelog](changelog.md); for what was tried and dropped see
`benchmarks/TRAJECTORY.md`.

Dates are when the decision was made. "PR" numbers refer to
`github.com/saswattulo/NoMem`.

## Direction and rules

- **2026-12-26: `qa_bench.py` gained `--archival-ratio`.** `NoMem.deep_retrieval()`
  sets `archival_ratio="auto"`, but the benchmark harness had no flag for
  it at all, so no run — including the 2026-12-21 sweep that produced the
  78.5 J headline number — ever actually exercised that part of the preset;
  every run left it at the constructor's 0.3 default. Added so the preset
  could finally be scored exactly as shipped. *Why not change the
  default:* omitting the flag must keep reproducing every past run/cached
  context file unchanged.
- **2026-12-26: `bge-small-en-v1.5` doesn't replace the default Model2Vec
  embedder, or ship as an accuracy-motivated opt-in.** A free, no-LLM
  evidence-recall audit (`research/2026-12-26-embedder-comparison/`) found
  bge-small packs more gold evidence into `deep_retrieval()`'s context in
  every LoCoMo category (question-level full coverage 87.6% -> 91.9%), at
  a real cost (~28x slower `add()`, ~6x peak RSS). A paid LoCoMo J run
  with that evidence gain actually scored (77.99 J, 56.61 F1) came back
  essentially flat vs. the potion-base-8M baseline (77.92 J, 56.22 F1) —
  more evidence reaching context didn't reliably turn into more correct
  answers here. *Why not offered as an opt-in anyway:* the whole case for
  it was the accuracy gain, which didn't materialize; `SentenceTransformerEmbedder`
  already exists as a general-purpose opt-in for other reasons (e.g. users
  who want sentence-transformers models specifically), so nothing new is
  added. See `research/2026-12-26-deep-retrieval-bge-small-qa-run/`.
- **2026-12-25: Warn, don't silently no-op, when `conflicts` is enabled but
  `annotate=False`.** Slot-fact extraction and contradiction detection both
  run inside the annotation step (`NoMem.add()`'s `if self.annotate:`
  block), so `annotate=False` always disables both, even though
  `ConflictConfig(enabled=True)` is the default and most callers never
  touch `conflicts=` at all. A caller who only meant to turn off
  annotation (e.g. for a bare, model-free retrieval-only mode) got no
  signal that facts and conflicts quietly stopped working too. *Why not an
  error:* the combination is sometimes genuinely intended (disabling
  everything at once), so a warning that names the conflict and how to
  silence it is enough; this was found during an engineering-quality pass
  looking specifically for silently-ignored or conflicting constructor
  options.
- **2026-12-25: `deep_retrieval()`'s own J score is unverified; its
  docstring no longer implies it was measured.** The 2026-12-21 sweep that
  produced 78.5 J ran `qa_bench.py` with `retrieval_top_k=200`/`pool=200`
  only — it never passed `archival_ratio`, so it ran at the constructor's
  0.3 default, not `"auto"`. `archival_ratio="auto"` was added to the
  `deep_retrieval()` preset afterward, on PR #71's separate (lower-budget)
  measurements, so the preset as shipped combines two things that were
  never jointly measured. *Why not fixed by re-running the sweep:* a
  correct fix is a fresh paid run of the exact shipped preset, which needs
  Saswat's cost confirmation first (standing rule); the docstring is
  corrected now because an inaccurate performance claim is worse than an
  honest "unverified," and this costs nothing. A free, no-LLM evidence
  audit of the same shipped config across all 1,533 answerable LoCoMo
  questions found 87.6% have every gold evidence turn retrieved and
  packed (9.7% partial, 2.7% none), with open-domain (68.8% fully packed)
  and multi-hop (81.1%) still the weak categories — almost entirely
  retrieval misses (evidence never reaching the top-200 pool), not
  packing/budget misses (2.7% of evidence turns). This doesn't say what
  the preset's J actually is, only that its retrieval/packing stage looks
  solid; the gap between 87.6% evidence coverage and the unrelated 78.5 J
  figure may be mostly reader/judge error on already-present evidence, but
  that can't be confirmed without the paid run above.
- **2026-12-25: Add `ruff` in CI, pyflakes-only, excluding `research/`.**
  Catches unused imports/variables and undefined names; deliberately no
  style/formatting rules, since the codebase's compact, one-liner-heavy
  style is a choice (see `CONTRIBUTING.md`'s complexity section), not
  something to fight with a linter. *Why:* a quick engineering-hygiene pass
  across the whole repo found this was the only real gap (no lint or type
  checking existed at all); scoped to pyflakes only because a fuller
  ruleset (pyupgrade, pycodestyle line-length/one-liner rules) would force
  a disruptive, purely cosmetic rewrite with no correctness benefit.
  `research/` is excluded because it holds frozen, as-run experiment
  snapshots — editing them for lint would mean editing history.

- **2026-12-22: 0.9.0 is a minor release**, not a patch. PRs 66-80 since
  0.8.0 add several opt-in features (`deep_retrieval()`, budget-aware
  top-k, adaptive archival allocation, cost-aware packing,
  `strict_budget`), two correctness fixes (stale token-counter cache,
  bitemporal slot ordering), and the `content/docs/` agent-facing set —
  nothing changes default behavior. *Why:* semver; a minor bump reflects
  the new features without implying a break.

- **2026-12-20: Add `research/`, a repo folder for raw research dumps, with
  a naming and frontmatter convention aimed at agents, not just humans.**
  Any agent or person investigating an area (retrieval, conflicts, temporal
  handling, scaling, ...) drops its write-up there as
  `research/YYYY-MM-DD-topic-slug.md` (or a same-named directory when there
  are scripts or data alongside it), with required frontmatter (`date`,
  `agent`, `area`, `status`, `related`, `summary`). *Why:* PR #66's
  entity-carryover ranker experiment nearly duplicated an earlier
  recall-gap finding, caught only by chance cross-checking; the two
  existing research dumps that prompted this folder — the 2026-12-05
  LLM-free robustness findings report and the 2026-12-05 LoCoMo failure
  analysis — lived only as project files, not in the repo, so a fresh agent
  had no way to find them unprompted. The folder is explicitly *not*
  canonical: `docs/decisions.md`, `CHANGELOG.md`, and `content/docs/`
  remain the logs of what actually happened; `research/` is the working
  material behind those entries, kept so the next investigation starts
  from what's already known instead of from zero. The failure-analysis
  scripts were brought in as-is; their large, fully-reproducible JSON
  outputs (~1.8 MB) were deliberately left out of the repo.

- **2026-12-20: Fix the invalid-interval bitemporal bug by refusing to close
  a newer open slot with an older message's time; full point-in-time
  queries stay out of scope for now.** A single-value slot fact (e.g.
  `location`) is closed with the message's own timestamp whenever a new
  value for the same subject/attribute arrives. If that message's timestamp
  is *earlier* than the currently open slot's `valid_from` (a backfilled
  import, a corrected timestamp, any out-of-event-time arrival), the old
  code still closed the open (newer) slot with the older time, producing
  `valid_to < valid_from`. `NoMem._apply_slots()` now compares the new
  message's timestamp against each open slot's `valid_from`: it only closes
  a slot that started at or before the new message's time, and otherwise
  records the new value as already-superseded history (`valid_to` set to
  the open slot's `valid_from`) rather than touching the slot that's
  chronologically current. *Why:* an external research review reproduced
  the invalid interval directly (insert a newer-dated fact, then an
  older-dated one); the fix is scoped to the narrow correctness bug the
  review found. It does **not** implement the review's full proposal
  (separate event-time/transaction-time columns, `as_of` queries, or
  rebuilding overlapping intervals when several out-of-order facts for the
  same attribute arrive in one batch) — two facts both older than the
  current one, inserted in the wrong order, can still get overlapping
  historical windows. That's a larger, separate change if it's ever needed.

- **2026-12-17: Add `content/docs/`, an agent-facing content source set, and
  require it to be updated on every release.** Six files
  (00-overview through 05-timeline) cover architecture, retrieval and
  reranking, verbatim handling and conflict resolution, canonical benchmark
  numbers, and a chronological project narrative, restructuring
  `docs/decisions.md`, `CHANGELOG.md` and the MkDocs `docs/` pages rather
  than duplicating them. *Why:* Saswat is publishing NoMem's story and
  numbers across LinkedIn, Discord, Reddit and a multi-part blog series,
  written with the help of other AI agents; those agents need a single,
  accurate, versioned source to draft from instead of re-deriving numbers
  from scattered docs or carrying stale ones forward. Kept outside `docs/`
  (the MkDocs site) because it's written for a different reader and updated
  on a different cadence; `docs/releasing.md` and `CONTRIBUTING.md` now
  name updating it as a release-checklist step.
- **2026-12-17: 0.8.0 is a minor release.** It ships the memory inspector
  (`nomem inspect`, PR 58, plus dropdown fixes PRs 61/63), the Docker image
  (PR 57), the reproducible benchmark kit (`benchmarks/kit/`, PR 59), and
  the JS/TS SDK (`nomem-sdk`, PR 60, not yet published to npm). No breaking
  changes to the Python package, HTTP API or MCP server. *Why:* semver; a
  patch number would understate new user-facing surface (a CLI subcommand,
  a published Docker image, a new package), even with no breaking change.
- **2026-12-15: Ship a JS/TS SDK (`nomem-sdk`) as a thin HTTP client, not a
  port of the retrieval logic.** `packages/nomem-sdk` wraps `nomem serve`'s
  routes with typed methods (`addMessage`, `context`, `search`, `facts`,
  `conflicts`, `stats`, `eraseUser`, ...) and a `NoMemError` carrying the
  server's `status`/`code`/`field`; its tests spawn a real `nomem serve` and
  exercise every route, including auth. *Why:* the rule engine, embeddings
  and conflict detection are Python and stay there; a JS client only needs
  to speak the JSON API correctly, so duplicating that logic in TypeScript
  would be a second copy to keep correct instead of one. Publishing to npm
  is deferred until Saswat confirms the package name and release flow.
- **2026-12-15: Package the benchmark suite as a reproducible kit**
  (`benchmarks/kit/`: pinned dataset commits, a single `run.sh` entrypoint,
  a Dockerfile, documented cost and a guide to adding a competitor), and pin
  the LoCoMo and LongMemEval fetch URLs in `benchmarks/README.md` to commit
  hashes instead of `main`/latest. *Why:* an outside reader could not
  reproduce the headline numbers without reading six scripts and guessing
  at dataset versions; this is a P0 product item from the 2026-12-05 market
  report. Paid stages (`--qa`, `mem0-infer`) stay opt-in behind an explicit
  flag that states the cost, per the "confirm cost first" rule below. Found
  and fixed a bug while testing it: `run_all.py`'s summary crashed on a
  stale `"heldout"` key (`updates_bench.run()` returns `dev4`/`neg_dev`/
  `neg_heldout`), so the whole suite always failed before printing its last
  line.
- **2026-12-14: Run a full benchmark sweep after every release, and keep
  the README/docs results in sync with it.** *Why:* the Answer-accuracy
  table in `docs/benchmarks.md` had drifted out of sync with the README and
  `docs/comparison.md` (stale 74.2/72.4/3.3 instead of the re-measured
  75.4/74.9/3.1), and version/date labels like "main after 0.4.0" no longer
  matched the current release — both confusing for a reader. `docs/benchmarks.md`
  now includes the same `docs/_accuracy_table.md` snippet as
  `docs/comparison.md` and the README, so there is one source of numbers
  instead of three to keep aligned by hand.
- **2026-12-11: Keep this log.** Every decision gets a dated line with its
  reason, added in the PR that carries it. *Why:* the reasons were scattered
  across PR descriptions and chat; a later reader (or a new contributor)
  could see what was done but not why.
- **2026-12-07: Park the Mem0 `infer=True` benchmark re-run** (about $3.50
  for a fair re-run). *Why:* the published 69.4 is still the comparison
  number, and the re-run only matters after the next set of retrieval gains.
- **2026-12-05: Compare only against Mem0 `infer=True`; do not run `infer=False`
  again.** Always label a Mem0 row with its mode. *Why:* `infer=False` is not
  how Mem0 is meant to be used, so beating it proves little; the docs lead
  with `infer=True` since PR 29.
- **2026-11-30: Confirm the setup before any paid benchmark.** Systems,
  modes, models, dataset and cost are agreed first, then the run goes ahead.
  *Why:* runs cost real money and a wrong setup wastes it.
- **2026-11-28: NoMem makes no LLM calls, anywhere.** No LLM compactor, no
  LLM fact extraction, no LLM rewriting of dates; an LLM appears only in the
  benchmark harness as reader and judge. *Why:* it is the product's
  difference from Mem0: $0 per write, 2.7 ms adds, and verbatim storage
  scored higher than write-time extraction (PRs 1, 13, 21).
- **2026-11-28: Store messages verbatim, index them richly, decide at read
  time.** *Why:* write-time extraction bets on what will matter later;
  read-time ranking does not have to.
- **2026-07: SQLite is the default store, with FTS5 keywords** (since v0.1).
  *Why:* one file, no server, nothing to run. Postgres joined later as an
  option (see below).
- **2026-11-27: Contradictions are flagged, never silently resolved.** A
  conflict is linked and shown; the old fact is not deleted (PRs 3, 4). *Why:* rules
  cannot be certain which statement is right, so the agent gets both.
- **2026-12-11: Commits are authored as Saswat, one small commit per piece of
  work, on branches named for the work** (`fix/...`, `feat/...`, `docs/...`,
  never `claude/...`). *Why:* the repository is Saswat's and the history
  should be reviewable and read as his.

## Retrieval and accuracy

- **2026-12-26: `NoMem.deep_retrieval()`'s own LoCoMo J, measured for the
  first time (77.92 J, 56.22 F1), is essentially flat vs. the 78.5 J
  config it's based on.** The 2026-12-21 sweep never actually set
  `archival_ratio`, so its 78.5 J config ran at the constructor's 0.3
  default, not the `"auto"` the shipped preset uses (see 2026-12-25 below).
  Scoring the preset exactly as shipped (PR #90 added the missing
  `--archival-ratio` CLI flag to make this possible) gives 77.92 J / 56.22
  F1 — within a point of 78.5/56.3, so `archival_ratio="auto"` makes
  essentially no difference to LoCoMo at this budget/depth, consistent
  with the existing finding that adaptive archival/cost-packing mainly
  help LongMemEval. Single run, no bootstrap CI, ~$1.12 (gpt-4o-mini,
  1,540 questions) — about double the ~$0.55 pre-run estimate, since that
  estimate came from the 2026-12-21 sweep's *average* across 4 configs at
  mixed budgets and this run is the most expensive one (4K) on its own.
  Per-question rows saved to this project's shared files this time (not
  the repo, per the no-raw-text convention), unlike the 2026-12-21 sweep's
  rows, which were never saved anywhere and blocked a wrong-answer
  breakdown (PR #83). See
  [research/2026-12-26-deep-retrieval-qa-run](https://github.com/saswattulo/NoMem/tree/main/research/2026-12-26-deep-retrieval-qa-run).

- **2026-12-22: Add `NoMem.deep_retrieval()`, an opt-in classmethod preset
  for the best-measured 4K/retrieval_top_k=200 config.** Equivalent to
  `NoMem(max_tokens=4000, retrieval_top_k=200,
  retrieval=RetrievalConfig(pool=200), archival_ratio="auto")`; any field
  can be overridden by keyword, the rest keep the preset's value. The
  plain `NoMem(...)` constructor's defaults are unchanged. *Why:* the
  budget/retrieval-depth sweep below found this the best config of the
  four tried; giving it a name makes it easy to reach for without every
  caller re-deriving the same two non-default knobs, while keeping it
  opt-in since it is one held-out run, not re-validated on LongMemEval.

- **2026-12-21: `retrieval_top_k`/pool at 4K (K200) is the best measured
  LoCoMo QA config so far; 8K is not recommended.** A paid LLM-judged J
  sweep across 4 configs (PR #76 added `--retrieval-top-k`/`--search-pool`
  to `benchmarks/qa_bench.py` to make this possible) found J improving from
  the 1K baseline (74.9) through 2K/K50 (77.4) and 4K/K100 (78.0) to a peak
  at 4K/K200 (78.5, also the best F1 at 56.3), then *regressing* at 8K/K200
  (77.4) — almost entirely a temporal-category drop (78.8 to 73.5). *Why:*
  more budget and deeper retrieval help up to a point, but doubling the
  budget again without changing retrieval depth let the model search a much
  longer prompt for the same evidence, which hurt rather than helped — a
  lost-in-the-middle-style effect consistent with the 2026-12-05 failure
  analysis. No production defaults changed (`retrieval_top_k` default stays
  30); this only used the new opt-in CLI flags for an experiment. See
  [research/2026-12-21-locomo-budget-qa-sweep.md](https://github.com/saswattulo/NoMem/blob/main/research/2026-12-21-locomo-budget-qa-sweep.md).

- **2026-12-21: Confirmed PR #71 (query-aware archival allocation) and PR
  #72 (cost-aware packing) together change nothing for default callers.**
  Both land as opt-in (`archival_ratio="auto"`, `packing_strategy="cost"`),
  off by default, so a combined free benchmark sweep on `main` with both
  merged and every option left at its default
  (`benchmarks/kit/run.sh --full`) was run as a no-op regression check, per
  the standing rule to sweep after every release. LoCoMo context recall
  77.3% (1,531 q, 1,000 tokens), LongMemEval context recall 77.3% (470 q),
  scale (100k messages, 8/8 planted facts, 0/500 budget-invariant
  violations) and contradiction/negation detection all consistent with
  prior individual PR numbers. *Why:* two PRs that both touch retrieval
  config landed close together; confirming the combination introduces no
  regression is cheap (no LLM, no cost) and catches an interaction a
  single-PR review could miss. See
  [research/2026-12-21-post-merge-sweep](https://github.com/saswattulo/NoMem/tree/main/research/2026-12-21-post-merge-sweep).

- **2026-12-21: Keep cost-aware archival packing opt-in.**
  `packing_strategy="cost"` discounts raw hit relevance by the fourth root
  of the estimated rendered line token cost (floor 10). Both greedy passes
  share that order, while displayed memories remain in original search rank
  (or chronological order when update labels are enabled). The budget check
  still counts the actual rendered block. *Why:* a separate ranking-only
  experiment showed larger gains on LongMemEval's longer turns than on
  LoCoMo; compact memories are not necessarily better evidence, so keep the
  default unchanged. When a reranker is configured, preserve its rank order
  because head and tail scores may be on different scales. See
  [native packing validation](https://github.com/saswattulo/NoMem/blob/1a86d17e7ead1126d4a74ab0815fcd5ca71bc8fc/research/2026-12-21-cost-aware-packing/README.md).

- **2026-12-20: Opt-in query-aware initial archival reservation.**
  `archival_ratio="auto"` starts at min(30%, archival_max_ratio), raises
  the initial share to at most 90% (bounded by archival_max_ratio) only
  when more than 2k tokens remain and at least three of the first five
  hits (including the best hit) are short (at most 64 message tokens), older
  direct matches outside the baseline recent window. No second search,
  model, reranking or packing changes. *Why:* the earlier
  [allocation ablation](https://github.com/saswattulo/NoMem/tree/main/research/2026-12-20-retrieval-ablation)
  found a small gain from a 90% initial slice at 4k on LoCoMo with K100
  (89.81% to 90.07%), but a loss on the sampled LongMemEval
  (90.05% to 89.55%); long assistant turns also characterize the latter.
  The conservative thresholds are a new heuristic, not previously
  optimized. Numeric ratios/defaults retain their behavior; auto respects
  a lower maximum (including zero). Keep it opt-in because a larger
  reservation can displace recent memories. See the follow-up research
  validation; all results are evidence recall, not QA accuracy.

- **2026-12-20: Add opt-in budget-aware context Top-K.**
  `NoMem(retrieval_top_k="auto")` resolves to 30 for a context budget up
  to 1,000 tokens, 50 up to 2,000, and 100 above that; it resolves on every
  context build, including when `MemoryService` changes the request budget.
  An explicit integer still fixes the depth (0 disables archival retrieval),
  the default stays 30, and direct search, the ranker pool and archival
  allocation are unchanged. *Why:* the
  [candidate depth ablation](https://github.com/saswattulo/NoMem/tree/main/research/2026-12-20-retrieval-ablation)
  measured 85.48% to 89.81% LoCoMo evidence recall (1,531 labelled
  questions) at a 4k context budget when K increased from 30 to 100,
  with only 0.10 percentage points of gain at 1k. At 2k K50 recovered
  most of the observed benefit with less latency than K100. The tiers
  use the configured total budget, as in the experiment, and cap the
  automatic search depth at 100 even for larger budgets. They are a
  heuristic (intermediate budgets were not tuned); no QA gain is claimed.
  Keeping the policy opt-in avoids imposing the latency and changed recent
  context trade-off on existing applications. The chosen K appears in
  `ContextResult.explain()`. No models, dependencies or storage changes.

- **2026-12-20: Fixed `entities()` capturing a possessive `'s` as part of
  the name** (e.g. "Caroline's" instead of "Caroline"), found while
  re-measuring the "evidence not in top-100" miss rate on current `main`:
  of 1,533 resolvable LoCoMo questions, 71 (4.6%) still have no evidence
  turn in the top 100 after the Dec neighbour-indexing/captions PRs
  (down from the Dec 5 baseline's 38% of *wrong answers*, a different
  denominator but the same direction). A possessive question never
  matched a plain mention of the same name, so the `entity` ranker
  silently couldn't use it on any "What is X's ...?" / "What does X's
  ... ?" question — a large share of LoCoMo's phrasing. Fixed in
  `nomem.annotate.entities()`; verified "O'Brien"-style genuine
  apostrophe-in-name spans are unaffected. Full suite (527 tests)
  unchanged; this alone moved the top-100 miss count only slightly
  (still being measured against `build_context()`'s LLM-free gold-in-context
  proxy, which stayed flat at ~58.6%, within noise) — shipped on its own
  merits as a real, isolated bug, not for a headline number.
- **2026-12-20 (parked, not shipped): a session-wide entity-carryover
  ranker** (`carry`: find a turn within N messages *after* one naming a
  query entity, so a pronoun-only reply like "They give me the strength to
  keep going" is findable through whoever "they" names earlier in the
  session). Prototyped (`nomem/store.py` `carry_ranked`, a new rank-only
  ranker in `nomem/retrieval.py`, off by default) and measured free:
  rescued only 3 of the 71 fully-missing LoCoMo questions (68/1533,
  4.4%), and `build_context()` gold-in-context was flat (903 -> 904/1540,
  noise), despite a cheap stemmed-word-overlap feasibility check
  suggesting up to 49/71 were reachable. *Why parked:* the gap between
  the feasibility estimate and the real implementation is that
  `annotate.entities()` only extracts capitalized proper nouns, while most
  of the remaining missing turns are answered through a common-noun
  referent ("my friends and family", "my mentors") that's never a
  capitalized entity and so never anchors the carry window. Closing that
  needs a broader topic/keyphrase carryover, which risks the same
  precision problems PR 33's near-ranker had to guard against (see the
  12-05 robustness research), so it's parked rather than shipped for a
  measured-noise result.
- **2026-12-18: Added a `diet` slot pattern for resuming meat-eating**
  ("I started/begun/gone back to eating meat/chicken/fish/pork/beef/
  dairy"). Found while debugging a report that the inspector's Conflicts
  tab showed nothing for a vegetarian-then-chicken scenario: the inspector
  and `/api/conflicts` were correct, but no `diet` slot pattern matched
  resuming meat, so there was no competing value to flag against an
  earlier vegetarian/vegan statement. *Why:* `diet` is a safety attribute
  (`SAFETY_ATTRIBUTES`); verified no regression on the full suite (511
  tests) or the sealed held-out contradiction sets (dev4 25/30, neg_heldout
  19/20, both unchanged, 0 false flags).
- **2026-12-12: Re-measured the LoCoMo J headline after the Dec 11
  robustness PRs** (Unicode normalization #43, negation-aware slots #42,
  contradiction rules #40, thread safety/WAL #47, server tenancy #46,
  property/fuzz fixes #44/#45/#48/#50), same harness and gpt-4o-mini setup
  as before. NoMem search rose 74.2 -> 75.4, `build_context()` 72.4 -> 74.9;
  the lead over real Mem0 `infer=True` (69.4, not re-run) widened from +4.7
  to +6.0 points (95% CI +3.7 to +8.4). *Why:* Saswat asked to confirm the
  robustness work didn't cost accuracy before updating the headline numbers
  used on his resume. Fixed a real bug found along the way: `qa_bench.py`
  was missing its `locomo_text` import and could not run on main.
- **2026-12-11: Normalise Unicode (NFKC, case-fold, strip zero-width and
  bidi characters) before indexing and hashing; stored text stays
  unchanged** (PR 43). Chinese, Japanese and Thai are searched by character
  pairs. *Why:* every Hindi, Japanese or emoji-only message had the same
  duplicate keys and collapsed in search; English results are identical to
  0.6.0 (checked on every LoCoMo top-10 and context).
- **2026-12-11: Negation and hedges are read with ConText-style scope rules**
  (PR 42). Hypotheticals and other people's facts write no fact; hedges lower
  confidence; `medication`, `intolerance`, `accessibility`, `allergy` and
  `diet` are safety slots, so closing one always links a visible conflict.
  *Why:* "I don't work at Google anymore" must close the fact, and a wrong
  guess about an allergy is worse than a noisy flag. Sealed held-out set:
  19 of 20 caught, 0 false flags.
- **2026-12-07: Third round of contradiction rules, scored on a fresh
  held-out set written before the changes** (PR 40). 14 to 21 of 30 caught,
  0 false flags. *Why:* rule systems overfit their own tests; a sealed set is
  the only honest score. The old 25-item set is now tuned-on and no longer
  reported as held-out.
- **2026-12-06: Latest-mention labels ship opt-in** (`update_labels=True`,
  PR 36). *Why:* knowledge-update questions rose 75.6 to 84.6 but counting
  and open-domain questions fell; net change was not significant.
- **2026-12-06: Context ordering ships opt-in, off by default.** *Why:* same
  trade-off as the labels; no net gain worth changing the default and the
  benchmark contexts.
- **2026-12-06: The cross-encoder reranker (PR 35) was parked, then merged
  and released in 0.6.0 as opt-in** (`reranker=CrossEncoderReranker()`,
  `pip install "nomem-ai[rerank]"`). *Why parked:* about 190 ms per query on
  LoCoMo and 800 ms on LongMemEval is a real cost for everyone. *Why merged:*
  context recall 77.1 to 80.5 and every category up, so users who want it can
  have it; it stays off by default and the first-pass order is the fallback.
- **2026-12-06: Neighbour-aware indexing only links short exchanges** (each
  turn at most 400 characters, PR 33). *Why:* linking long turns blurred
  neighbours and cut LongMemEval context recall by 2.4 points.
- **2026-12-06: Index photo and file captions, using the dataset's own
  captions (`blip_caption`), never annotator queries** (PR 34). `--no-captions`
  reproduces older runs. *Why:* Mem0's and Letta's LoCoMo harnesses do the
  same; using the annotators' `query` would leak answers.
- **2026-12-05: Weekdays resolve by tense** (PR 32): forward for plans, back
  for retold events. *Why:* "See you Friday" always resolved to the past
  Friday, and the failure analysis showed temporal misses were mostly date
  problems.
- **2026-12-05: Fix retrieval from the bottom up: sort the 403 wrong answers
  by cause before reading papers.** *Why:* it produced a more useful plan
  than a papers-first report, which was mostly about reranking.
- **2026-12-04: Restore the named-date boost lost in a merge, and run the
  tests on main after merging a refactor and a feature together** (PR 30).
  *Why:* PRs 27 and 28 together silently dropped a ranking boost.
- **2026-12-01: Resolve relative dates ("yesterday", "last Friday") against
  each message's timestamp with rules** (PR 23). *Why:* "yesterday" is useless
  a month later; this is what recovered the temporal gap without an LLM.
- **2026-12-01: Cross-session recall is opt-in** (`scope="user"`, PR 22).
  **Whether it should become the default is undecided.** *Why:* it matched
  one-session recall on LoCoMo and LongMemEval, but changing the default
  changes what existing callers see.
- **2026-11-30: `build_context` considers 30 matches and stretches its slice
  to 90%** (PR 19). *Why:* it moved LoCoMo J from 62.5 to 70.7.
- **2026-11-28: Fuse ranker scores, not ranks** (PR 12). *Why:* it closed a
  20-point LongMemEval recall gap; rank fusion had made Model2Vec hurt recall.
- **2026-11-28: Entities in more than 2% of turns are ignored by the entity
  ranker.** *Why:* common names matched everything and cut R@5 by 11 points.
- **2026-11-27: Passage indexing of long turns was dropped** (turn R@5 fell
  from 78.5 to 64-76). Other dropped experiments are in
  `benchmarks/TRAJECTORY.md`.

## Storage, scale and privacy

- **2026-12-31: `guard_memories` defaults to `True` in `NoMem` (it already
  defaulted to `True` in `MemoryService`); the Known-facts card, pinned
  facts and the working window are now flagged the same way retrieved
  memories were.** A stored-prompt-injection audit (pasted by Saswat, see
  the "Check NoMem security and score audit" thread) found the guard
  genuinely off by default for any application using `NoMem` directly
  (PR #46 had turned it off there deliberately, to keep benchmark contexts
  unchanged) and found only the retrieved-memories `<memories>` block
  actually guarded — `_state_card()` (pinned + slot facts) and the working
  window were rendered with no flagging or fencing at all, confirmed by
  reading the code directly. Fixed by: flipping the library default;
  appending the existing `flag_note()` to an instruction-like pinned/slot
  fact line on the state card; and giving the working window the same
  treatment via a new `_window_item()` (a plain turn's content plus its
  flag, if any, with the real token cost of *that* — not the unflagged
  cost — accounted against the budget, so the strict-budget guarantee
  still holds for a flagged turn). The working window is flagged, not
  fenced in a `<memories>`-style tag: each turn is already its own
  `{"role", "content"}` chat message, not a block that needs a closing tag
  defused, so there's nothing to wrap. Every benchmark harness (`qa_bench`,
  `locomo_bench`, `longmemeval_bench`, `lme_qa_bench`, `cross_session_bench`,
  `scale_bench`, `stress`, `mem0_bench`, `perf_bench`, `updates_bench`) now
  passes `guard_memories=False` explicitly, verified by constructing
  `NoMem` with the same merged kwargs each harness uses and confirming no
  `<memories>`/`[FLAG` text appears; scored contexts and headline numbers
  are unaffected. *Performance:* the working window's flag check is only
  run on a turn that already fits the plain token budget — a turn far over
  budget (the common case for something dropped outright) is rejected on
  its cheap cached token count first, so a single huge message doesn't pay
  for a regex scan it was never going to need.
  *Deliberately left open, from the same audit:* a pinned fact's overwrite
  is still last-write-wins with no provenance or `updated_by` history —
  only the new value's own content is flagged on its own merits (T9 in the
  audit's test matrix, partly covered: `test_pinned_fact_overwrite_flags_
  the_new_value_but_keeps_no_provenance`); split-payload/encoded-payload
  and non-English instruction detection (the regex guard is still English
  text only); and the network-bind/per-user-cap hardening items (tracked
  as a separate PR). The audit's claim that NoMem has no cross-encoder
  reranker was already out of date (`nomem/rerank.py`, shipped in 0.6.0).
- **2026-12-31: Servers refuse to bind a non-loopback host with no key, and a
  write key can no longer grow one user's pinned facts or conflict table
  without limit.** Same audit as the guard-default change above. Two
  findings, confirmed directly against the code: `nomem serve --host
  0.0.0.0` with no `--api-key`/`--keys` only printed a warning and still
  started (so every caller became admin on an open network); and
  `remember()`/`POST /v1/facts` and contradiction detection had no cap at
  all, so a compromised or careless write key could grow a user's `facts`
  or `conflicts` table without limit. Fixed by: `serve()`,
  `mcp_server.run()` (`sse`/`streamable-http`) and `inspector.serve()`
  raising `nomem.auth.InsecureBind` instead of warning, unless an
  `api_key`/`KeyRing` is configured or `allow_insecure=True` is passed
  explicitly (CLI: `--allow-insecure`); and `upsert_fact()`/
  `add_conflict()` in both `SQLiteStore` and `PostgresStore` evicting the
  least-recently-updated fact or lowest-confidence conflict once a user is
  at `MAX_PINNED_FACTS_PER_USER` (500) / `MAX_CONFLICTS_PER_USER` (2,000).
  *Why eviction and not a hard refusal:* consistent with the rest of
  NoMem's budget philosophy (a context never errors out over budget, it
  drops the lowest-priority item) and keeps `remember()`/conflict detection
  from ever raising for an ordinary caller; a user genuinely running past
  either cap loses only their oldest pin or weakest contradiction link, not
  the write itself. *Not done here:* rate-limiting write keys by volume
  (audit §2.8) — caps bound storage growth, not request-rate CPU cost.
- **2026-12-31: `docker-compose.yml` requires `NOMEM_API_KEY`; the README/
  `docs/server.md` Docker quickstarts pass it explicitly.** Caught while
  preparing the 0.10.0 release that ships the insecure-bind refusal above:
  the published image's default command binds `0.0.0.0` inside the
  container's own network namespace (needed for the published port to work
  at all), which the refusal now treats as non-loopback — so the exact
  `docker run`/`docker compose up` one-liners in the docs would crash-loop
  the container with no key configured. Fixed by making
  `docker-compose.yml` read `${NOMEM_API_KEY:?...}` (compose itself refuses
  to start with a clear message if it's unset) and updating both
  quickstarts to pass `-e NOMEM_API_KEY=...`, with `--allow-insecure`
  documented as the explicit opt-out for a local-only try. *Also added:*
  Postgres-backed cases for the per-user cap tests above
  (`tests/test_postgres.py`) — `tests/test_growth_caps.py` only covered
  `SQLiteStore`, so the `postgres` CI job ran green without ever exercising
  `PostgresStore`'s own eviction code.
- **2026-12-22: A message's cached token count is checked against the active
  `TokenCounter`'s signature before it is trusted; a mismatch falls back to
  recomputing live instead of silently exceeding `max_tokens`.** Each
  `TokenCounter` now has a `signature()` (class + public config, e.g.
  `ScriptCounter(margin=1.1)`), recorded in a new store-wide `nomem_meta`
  key (SQLite and Postgres) the first time a `NoMem` with a given counter
  touches the store. If a later `NoMem` opens the same store under a
  counter with a different signature, `build_context()` stops trusting that
  store's cached `tokens` column (which was written by the old counter) and
  recounts every candidate message live; a `UserWarning` fires once, and
  `NoMem.recount_tokens()` rewrites the cache so the fast path returns.
  *Why:* confirmed (research item 6) that `default_counter()` silently
  picks a different counter depending on whether `tiktoken` is installed —
  so the same code against the same persisted store, run once in a
  tiktoken-less dev environment and later in a production one with it
  installed, left old messages' cached counts from the lenient fallback
  counter uncorrected under the stricter one. Reproduced directly: a 50-token
  budget assembled a context that was really 168 tokens once admission used
  the stale cache. No schema migration needed (reuses `nomem_meta`, already
  used for the FTS rowid/tokenizer upgrades); Postgres gained the same
  `nomem_meta` table it previously lacked.
- **2026-12-22: Core memory still surfaces an overrun by default instead of
  truncating it (`test_core_larger_than_budget_is_surfaced_not_hidden`
  still holds the default to this); `NoMem(strict_budget=True)` opts into
  truncating a fixed `core` prompt that alone exceeds `max_tokens` (cut at
  the character level with a `[…]` marker, binary-searched to the largest
  prefix that fits; dropped entirely if even that doesn't fit), so the
  assembled context never exceeds the cap at all under that flag.**
  *Why:* a misconfigured persona is usually a one-time, caller-visible
  mistake better fixed at the source than silently truncated into a system
  prompt that reads as a different, unintended set of instructions — so
  that stays the default — but some callers need the cap held
  unconditionally (e.g. a hard downstream context-window limit), and
  character-level truncation is the only generic way to shrink arbitrary
  text (including unspaced scripts) to an exact token cap without a model.
- **2026-12-11: SQLite stores run in WAL mode with a busy timeout, and every
  store method takes a lock; `add()` is one transaction that rolls back on any
  error** (PR 47). Schema carries `PRAGMA user_version`, with layout changes
  as numbered steps in `nomem.store.MIGRATIONS` and a newer-than-this-NoMem
  file refused rather than misread. *Why:* the stress tests (PR 44) showed
  threads and processes could lose or half-write messages; before, 8 threads
  x 200 `add`+`build_context` raised about 300 errors and 16 processes x 300
  writes lost 7 messages.
- **2026-12-11: date rules only read 200 characters either side of a date,
  and only the first 64 KB of a message, for entities/facts/dates** (PR 47).
  *Why:* a 72 KB unpunctuated message took ~49 s to add and ~22 s per later
  read because date rules rescanned the whole text per weekday mention; after,
  0.5 s and 0.2 s. The message is still stored and keyword-indexed whole.
- **2026-12-11: the fallback token counter is script-aware (`ScriptCounter`),
  not 4-characters-per-token (`ApproxCounter`)** (PR 47). *Why:* 4
  chars/token undercounted Japanese by 2-3x; `ApproxCounter` stays as the
  benchmarks' fixed baseline, `ScriptCounter` is the new default when
  tiktoken is unavailable. `default_counter()` falls back on any tiktoken
  error (not just a missing install), so NoMem no longer crashes offline.
- **2026-12-11: strict `xfail` markers for fixed bugs are removed in their
  own PR, not left for the next change to notice** (PR 48, following up PR
  44's markers once PR 45 and PR 47 fixed what they covered). *Why:* a
  stale strict `xfail` turns into a CI failure (XPASS) the moment a fix
  lands elsewhere, on an unrelated PR that didn't cause it.
- **2026-12-11: `add(timestamp=...)` rejects values dates cannot be computed
  from (milliseconds, NaN, beyond year 9999) up front instead of converting**
  (PR 45). *Why:* guessing "this looks like milliseconds" can silently
  mis-date a message; a clear error with a "divide by 1000" hint cannot.
  Before, a millisecond timestamp left a half-indexed ghost message.
- **2026-12-11: Servers refuse `role: system`.** Only `user`, `assistant`
  and `tool` roles come over HTTP or MCP; the Python API still accepts
  `system` (PR 46, open). *Why:* a remote caller must not be able to write
  instructions into an agent's context.
- **2026-12-11: `guard_memories` is off by default in `NoMem` and on in
  `MemoryService`** (PR 46, open). It fences retrieved memories in
  `<memories>` and flags injection-like text. *Why:* off in the library keeps
  every benchmark context and headline number unchanged; on in the service
  because that is where untrusted text arrives.
- **2026-12-11: Servers use per-tenant API keys stored as SHA-256 hashes;
  tenant users are stored as `tenant::user_id`** (PR 46, open). *Why:* one
  shared key meant any caller could read any user's memories.
- **2026-12-11: Property, fuzz and stress tests run nightly in their own
  workflow, not on every push** (PR 44). Known-failing cases were committed
  as expected failures and flipped when the fix landed (PRs 45, 48). *Why:*
  the stress job takes about 6 minutes on CI.
- **2026-12-07: Mem0 comparisons stay at 1,000 tokens for NoMem and are not
  compared to Mem0's managed-platform scores** (92.5 on LoCoMo at about 7,000
  tokens per query). *Why:* the setups are not comparable and saying so keeps
  the numbers credible.
- **2026-12-06: Postgres is an optional store** (`nomem-ai[postgres]`, PR
  39), with BM25 computed in SQL using FTS5's formula so scores match
  SQLite's. SQLite stays the default. *Why:* a shared server database suits
  deployments where a local file does not; it must not add a dependency for
  everyone else.
- **2026-12-04: Erasing a user is real.** `erase_user()`, SQLite
  `secure_delete` on by default, `forget(..., scrub=True)`, HTTP
  `DELETE /v1/users/{id}`, and an MCP `erase_all_memories` tool that is off
  unless `--allow-erase` and needs `confirm="erase everything"` (PR 31).
  *Why:* an outside review found deleted text still readable in SQLite free
  pages.
- **2026-12-01: Above about 200,000 vectors NoMem uses an IVF index; below
  that an exact scan** (PR 24). *Why:* an exact scan takes 3 ms at 100k
  messages; most of the slowness was SQLite filters and lookups, not vectors.

## Packaging and product

- **2026-12-15: The memory inspector is a read-only stdlib web UI, not a new
  framework or a write surface on top of `nomem serve`.** `nomem inspect`
  reuses `MemoryService` (three new read-only methods: `users()`,
  `sessions()`, `messages()`) and serves one inline HTML/JS page with no
  build step, GET-only routes, and no auth. *Why:* the P0 item from the
  2026-12-05 product strategy research asked for a way to see what NoMem
  actually stored; a local dev tool should carry the same "no LLM, no heavy
  deps" ethos as the rest of NoMem rather than pull in a frontend toolchain.
- **2026-12-15: Ship a Docker image, published to `ghcr.io/saswattulo/nomem`
  on every GitHub release.** One multi-stage `Dockerfile` installs
  `nomem-ai[all]` and runs either server (`nomem serve` by default, or
  `nomem mcp ...` by overriding the command); a non-root user and a `/data`
  volume hold the SQLite file. *Why:* self-hosting without a local Python
  install was the top item in the 2026-12-05 product-strategy report; GHCR
  needs no extra credentials beyond the repo's own `GITHUB_TOKEN`, unlike a
  Docker Hub push.
- **2026-12-13: 0.7.0 is a minor release**, not a patch, even though PRs
  52-54 were docs/branding only. PRs 40-50 since 0.6.0 add negation-aware
  slots and new safety slots, Unicode-correct text handling, server tenancy
  with per-tenant keys, thread/WAL safety, schema migrations and the
  injection guard — and rejecting `role: "system"` on the HTTP/MCP servers
  is breaking for any client that stored system messages. *Why:* semver;
  a patch number would understate both the new behavior and the break.
- **2026-12-07: A hosted version is deferred** until the tool itself is good.
  *Why:* open-source adoption first (5 stars, about 786 downloads a week on
  5 December); the staged OSS-first path came from the 5 December market
  report.
- **2026-12-06: Publish the MCP server as `uvx nomem-mcp` and list it in the
  official MCP Registry** (PR 37). `nomem-mcp` is a thin package pinned to the
  same version as `nomem-ai`. *Why:* one-line setup for Claude Desktop, Cursor
  and Windsurf; versions are checked by `scripts/check_versions.py`.
- **2026-12-02: Lead the docs with real Mem0 (`infer=True`) and give 95%
  intervals on every accuracy score** (PR 29). Only the overall and
  single-hop leads are claimed as clear; temporal, multi-hop and open-domain
  are said to be within noise. *Why:* an outside critique found numbers
  drifting between pages and no intervals.
- **2026-12-02: Cyclomatic complexity is capped at grade C in CI** (radon and
  xenon, PR 27). *Why:* keeps functions reviewable; the first run split the
  six worst.
- **2026-11-28: The package is called `nomem-ai` on PyPI** (the name `nomem`
  was taken); the import stays `nomem`.
- **2026-11-28: Framework adapters ship for Claude, OpenAI Agents SDK,
  LangChain, LangGraph, LlamaIndex and CrewAI** (PR 11), with `forget()`.
  *Why:* people adopt memory through the framework they already use.
