# Changelog

## 0.10.0 (2026-12-31)

- **Fix:** the Docker quickstart in `README.md`/`docs/server.md` and the
  default `docker-compose.yml` stopped working once servers refuse an
  insecure bind (see below) — the published image always binds `0.0.0.0`
  inside its network namespace so the port mapping works, which the new
  check now treats as non-loopback, so a plain `docker run`/`docker compose
  up` with no key crash-looped. `docker-compose.yml` now requires
  `NOMEM_API_KEY` (compose refuses to start the container with a clear
  message if it's unset, rather than the container doing so); the README
  and `docs/server.md` quickstarts now pass `-e NOMEM_API_KEY=...` and
  mention `--allow-insecure` for a local-only try without a key.
- **Tests:** added Postgres-backed cases for the per-user fact/conflict
  caps below (`tests/test_postgres.py`) — the existing
  `tests/test_growth_caps.py` only exercised `SQLiteStore`, so the `postgres`
  CI job ran the whole suite but never actually exercised
  `PostgresStore.upsert_fact`/`add_conflict` eviction.
- **`guard_memories` now defaults to `True` in `NoMem`** (it already defaulted
  to `True` in `MemoryService`). A stored prompt-injection audit found the
  guard genuinely off by default in the library, and only the retrieved
  memories block actually fenced — the Known-facts card, pinned facts and
  the working window were not guarded at all. This release also flags an
  instruction-like pinned/slot fact on the state card and an
  instruction-like turn kept in the working window, the same `[FLAG: ...]`
  marker a retrieved memory already got; flagging never rewrites or drops
  text. **Behaviour change:** any application constructing `NoMem` directly
  (not through `MemoryService`) now gets fenced/flagged context by default;
  pass `guard_memories=False` to keep the old plain rendering. Every
  benchmark harness now passes `guard_memories=False` explicitly, so scored
  contexts and headline numbers are unaffected. Still open from the same
  audit: pinned-fact overwrites remain last-write-wins with no provenance
  or versioning (only the new value's own content gets flagged on its own
  merits); split/encoded-payload and non-English instruction detection; and
  the auth/network hardening items below. See `docs/decisions.md`.
- **The HTTP API, MCP server (`sse`/`streamable-http`) and `nomem inspect`
  now refuse to bind a non-loopback host with no key configured, instead of
  only printing a warning.** A security audit found the servers warned but
  still started, so an open network with no `--api-key`/`--keys` was one
  flag away. `nomem.http_api.serve()`, `nomem.mcp_server.run()` and
  `nomem.inspector.serve()` now raise `nomem.auth.InsecureBind` in that
  case; `nomem serve`/`nomem mcp`/`nomem inspect` report it as a clean
  `error: refusing to listen on ...` instead of a traceback. Pass
  `--allow-insecure` (or `allow_insecure=True` from Python) to serve
  beyond localhost deliberately without a key.
- **A write key can no longer grow one user's pinned facts or
  contradiction table without limit.** `remember()`/`POST /v1/facts` is
  capped at 500 pinned facts per user (pinning past the cap evicts the
  least recently updated one); contradiction detection is capped at 2,000
  conflicts per user (a new one past the cap evicts the lowest-confidence
  one). Both caps live in `nomem.store` (`MAX_PINNED_FACTS_PER_USER`,
  `MAX_CONFLICTS_PER_USER`) and are enforced the same way in the Postgres
  backend. See `docs/decisions.md`.
- **Free (no-LLM) evidence audit of `deep_retrieval()` as it actually
  ships** (4k budget, `retrieval_top_k=200`, `pool=200`,
  `archival_ratio="auto"`): across all 1,533 answerable LoCoMo questions,
  87.6% have every gold evidence turn retrieved *and* packed into the
  built context; 9.7% are missing some evidence, 2.7% all of it. By
  category, single-hop (97.0% fully packed) and temporal (95.8%) are
  solid; open-domain (68.8%) and multi-hop (81.1%) still have real
  retrieval gaps (26.2% and 13.9% of their evidence turns never even
  reach the top-200 candidate pool). Packing itself is a minor factor
  (2.7% of evidence turns retrieved but dropped by the budget) — the
  bigger remaining gap is evidence that's never retrieved at all. See
  `docs/decisions.md`.
- **Free comparison of Model2Vec `potion-base-8M` vs `bge-small-en-v1.5`
  for `deep_retrieval()`** (all 1,533 answerable LoCoMo questions):
  bge-small packs more evidence in every category (net +83 of 2,390
  evidence turns; question-level full coverage 87.6% -> 91.9%) at a real
  cost (~28x slower `add()`, ~6x peak RSS). See
  `research/2026-12-26-embedder-comparison/`.
- **Benchmarks:** `benchmarks/qa_bench.py` gained an `--archival-ratio`
  flag (float or `"auto"`), threaded into `NoMem(archival_ratio=...)`.
  Needed to actually score `NoMem.deep_retrieval()` as shipped: the preset
  sets `archival_ratio="auto"`, but the harness had no way to pass it
  through, so every run including the 2026-12-21 sweep left it at the
  constructor's 0.3 default. Omitting the flag reproduces old runs
  unchanged.
- **Benchmarks:** `NoMem.deep_retrieval()` scored exactly as shipped for
  the first time (77.92 J, 56.22 F1 on LoCoMo, gpt-4o-mini, 1,540
  questions) — essentially flat vs. the 78.5 J config it's based on,
  which never actually set `archival_ratio`. See
  `research/2026-12-26-deep-retrieval-qa-run/`.
- **Benchmarks:** `NoMem.deep_retrieval()` scored with `bge-small-en-v1.5`
  (via `benchmarks/qa_bench.py --embedder bge-small`): 77.99 J, 56.61 F1
  on LoCoMo — essentially flat vs. the 77.92 J/56.22 F1 baseline with the
  default Model2Vec `potion-base-8M` embedder, despite bge-small packing
  more gold evidence into context (found in
  `research/2026-12-26-embedder-comparison/`). Given bge-small's real
  latency/memory cost, this doesn't support switching the default
  embedder or offering bge-small as an accuracy-motivated opt-in. See
  `research/2026-12-26-deep-retrieval-bge-small-qa-run/`.
- **Fix:** `NoMem(annotate=False)` silently disabled slot facts *and*
  contradiction detection with no feedback, even when `conflicts=` was left
  at its default (`ConflictConfig(enabled=True)`) — both live inside the
  annotation step, so neither ever ran. Now warns at construction time
  naming the conflict and how to silence it (`annotate=True`, or
  `conflicts=ConflictConfig(enabled=False)` if disabling both really is
  intended). No behavior change, just a warning where there was silence.
- **Dev/CI:** added `ruff` in pyflakes-only mode (`[tool.ruff.lint] select =
  ["F"]` in `pyproject.toml`, new `lint` CI job) to catch unused
  imports/variables and undefined names; no style rules, and `research/`
  (frozen experiment snapshots) is excluded. Fixed the 24 findings it
  surfaced: mostly unused imports, plus two real issues — `Mem0Runner.fresh()`
  in `benchmarks/mem0_bench.py` computed a thread-safe session counter under
  its lock (`n = self.n`) but then read `self.n` again, unlocked, to build
  the session id, a latent race between concurrent `fresh()` calls; and
  `benchmarks/lme_qa_bench.py`'s mem0-infer context builder computed
  evidence spans (`_evidence(item)`) that were never used (the row already
  hardcodes `evidence_in_context: None` with a comment explaining verbatim
  matching doesn't apply under infer=True).

## 0.9.0 (2026-12-22)

- **Hard cap:** opt-in `NoMem(strict_budget=True)` holds `max_tokens`
  unconditionally, including for a fixed `core` prompt that alone exceeds
  it — truncated (character-level, with a `[…]` marker) instead of included
  in full. The default is unchanged: core memory still surfaces an overrun
  via a `budget_exhausted` log entry rather than silently losing the
  persona, which stays safer for the common "forgot to trim my prompt"
  case.

- **Fix:** a message's cached token count is now checked against the active
  `TokenCounter`'s signature before `build_context()` trusts it. Reopening a
  store under a different counter (e.g. the `ScriptCounter` fallback
  upgrading to an exact `OpenAICounter` once `tiktoken` becomes available)
  used to silently admit messages using the old counter's stale per-message
  counts, which could push the assembled context past `max_tokens` with no
  warning. Every `TokenCounter` now has a `signature()`; a mismatch against
  the signature recorded for the store falls back to recounting every
  candidate message live (correct, just slower) and raises a `UserWarning`.
  New `NoMem.recount_tokens()` rewrites the cache to restore the fast path.
  Stores gain a small `nomem_meta` table for this (Postgres did not have
  one before; SQLite already did, reused as-is) — no action needed unless
  you see the new warning.

- **Retrieval:** opt-in `NoMem.deep_retrieval()` classmethod preset (4,000
  token budget, `retrieval_top_k=200`, `retrieval=RetrievalConfig(pool=200)`,
  `archival_ratio="auto"`) for the best-measured LoCoMo config from the
  2026-12-21 budget sweep (J 78.5 vs 74.9 for the 1k default). Any field
  can be overridden by keyword; the plain `NoMem(...)` constructor's
  defaults are unchanged.

- **Benchmarks:** `benchmarks/qa_bench.py` gained `--retrieval-top-k` and
  `--search-pool` CLI flags (PR #76), letting the LoCoMo J/F1 harness sweep
  `NoMem(retrieval_top_k=..., retrieval=RetrievalConfig(pool=...))` instead
  of always using the library defaults. Defaults (30, 100) are unchanged,
  so the canonical 1K run and its cache files are unaffected. A follow-up
  paid sweep using these flags found 4K/retrieval_top_k=200 the best
  measured LoCoMo config (J 78.5) and 8K a regression (J 77.4); see
  `research/2026-12-21-locomo-budget-qa-sweep.md`.

- **Docs:** add a developer guide to choosing context budgets, Top-K,
  archival allocation and packing strategies, with workload-specific
  starting profiles, measured evidence-recall trade-offs, and a validation
  workflow. No runtime defaults change.

- **Retrieval:** optional `NoMem(packing_strategy="cost")` selects archival
  hits using relevance discounted by the fourth root of estimated rendered
  token cost. Ranking, display order, recent window and exact rendered-budget
  rules are unchanged; the default remains `"rank"`. Configured rerankers
  fall back to rank order. The choice appears in the context explanation.

- **Retrieval:** opt in to query-aware initial archival allocation with
  `NoMem(archival_ratio="auto")`. Uses already-retrieved short older direct
  hits and the remaining token budget to decide whether to raise the
  initial reservation, respecting `archival_max_ratio`. The decision is
  explained in the log, and the numeric default and normal packer are
  unchanged. No extra search or model calls.
- **Retrieval:** opt in to budget-aware archival candidate depth with
  `NoMem(retrieval_top_k="auto")` (also available through Python's
  `MemoryService`). Each context build selects K=30 at up to 1,000
  tokens, K=50 at up to 2,000 and K=100 above 2,000, and records the chosen
  depth in its explanation. The default remains fixed at 30, explicit
  integers and direct search retain their behavior, and context budgets
  still apply. A larger pool of hits may improve evidence recall at the
  cost of additional processing time.
- **Docs:** added `research/`, a repo folder for raw research dumps (deep
  research reports, failure analyses, experiments that didn't ship), with a
  naming convention (`YYYY-MM-DD-topic-slug.md`) and required frontmatter
  (`date`, `agent`, `area`, `status`, `related`, `summary`) aimed at AI
  agents picking up NoMem research, so they check for and cross-link prior
  work instead of duplicating it. Retrofitted the two research write-ups
  that previously only existed as project files (the 2026-12-05 LLM-free
  robustness findings report and the 2026-12-05 LoCoMo failure analysis)
  into the folder under this convention. Not a canonical log —
  `docs/decisions.md`, `CHANGELOG.md` and `content/docs/` remain that.
- **Fix:** a slot fact recorded with an older timestamp than the currently
  open one for the same subject/attribute (e.g. a backfilled import, or a
  corrected timestamp arriving after the live message) closed the *newer*
  open fact using the *older* message's time, giving it `valid_to <
  valid_from` — an invalid interval. For example, recording "I live in
  Bangalore" at a later timestamp and then "I live in Pune" at an earlier
  one left Bangalore's interval closed before it had even opened.
  `NoMem._apply_slots()` now only closes an open slot with a message whose
  own timestamp is at or after that slot's `valid_from`; an earlier-timed
  fact is instead recorded already-closed, as history superseded by the
  slot that's still open, so `valid_to >= valid_from` always holds and the
  chronologically newest fact always stays current. This does not yet give
  NoMem full point-in-time ("as of") queries over the fact history — see
  `docs/decisions.md`.
- **Fix:** a possessive question ("What is Caroline's identity?", "What does
  Melanie's family give her?") extracted the entity as `"caroline's"` /
  `"melanie's"` instead of `"caroline"` / `"melanie"`, because the
  name-matching regex allows an apostrophe mid-name (for "O'Brien") and so
  also swallowed the English possessive `'s`. The question's entity then
  never matched the same name as plainly mentioned in a stored message, so
  the `entity` ranker (and a to-be-added carry-over ranker, see below) could
  never find it. `nomem.annotate.entities()` now strips a trailing `'s`
  after capturing a name; "O'Brien" and other genuine apostrophe-in-name
  spans are unaffected (they don't end in `'s`). Found while investigating
  why NoMem's LoCoMo retrieval still misses a small, fully-diagnosed set of
  questions after the Dec 11 robustness PRs (see `docs/decisions.md`).
- **Docs:** added `content/docs/`, a multi-file, in-repo documentation set
  (architecture, retrieval and reranking, conflict resolution, canonical
  benchmark numbers, project timeline) meant as source material for AI
  agents drafting blog, LinkedIn, Discord and Reddit content about NoMem.
  Kept separate from the MkDocs site in `docs/`. Updating it is now a
  required step of the release checklist (`docs/releasing.md`).
- **Fix:** `nomem inspect`'s Session dropdown stayed stuck on a stale
  session id after switching the User dropdown to a user whose sessions
  didn't include it (e.g. "default") — the backend always returned the
  right sessions list, but the frontend never synced its own state to the
  one actually shown, so Messages/Facts/Conflicts kept loading for the
  wrong session. The page now picks the user's first real session when
  the current one isn't valid for them.
- **Fix:** resuming meat-eating after declaring a vegetarian/vegan diet
  (e.g. "I'm vegetarian." ... "I started eating chicken again last
  month.") wasn't flagged as a diet contradiction. The inspector's
  Conflicts tab showing nothing for this was a symptom, not the bug: the
  `diet` slot only had an extraction rule for *declaring* a diet
  (`I'm vegetarian/vegan/pescatarian/keto`), none for resuming meat, so
  the second message never wrote a competing `diet` slot value for the
  conflict detector to compare against. Added a pattern for "I('ve)
  started/begun/gone back to eating meat/chicken/fish/pork/beef/dairy",
  which now correctly links as a `slot` conflict against an earlier
  vegetarian/vegan statement.

## 0.8.0 (2026-12-17)

- **Fix:** `nomem inspect` loaded with both dropdowns stuck on "default"
  whenever the store's only real user/session wasn't literally named
  "default" (e.g. a store seeded only under `user_id=demo`), because the
  page always started from `state.user = state.session = "default"` and
  never checked whether that was a user or session that actually existed.
  The User dropdown would still render the right `<option>`s and look
  selected, but every subsequent fetch still queried for "default", so
  Messages/Facts/Conflicts came back empty. Loading the page, or switching
  the User dropdown, now falls back to the first real user/session when
  the current one isn't valid for them.
- **JS/TS SDK:** `packages/nomem-sdk` is a typed, thin HTTP client for
  `nomem serve` (`NoMemClient`: `addMessage`/`addMessages`, `forgetMessage`,
  `context`, `search`, `facts`, `pinFact`, `conflicts`, `stats`,
  `eraseUser`, `health`), with a `NoMemError` carrying the server's
  `status`/`code`/`field`. No retrieval logic lives in it — all of it stays
  in the Python server. Not yet published to npm.
- **Reproducible benchmark kit** (`benchmarks/kit/`): a single entrypoint
  (`run.sh`, or a Dockerfile) that fetches LoCoMo and LongMemEval pinned to
  fixed commits, runs the free retrieval/contradiction/stress suite, and
  gates the paid answer-accuracy stage behind an explicit `--qa
  --i-understand-the-cost` flag that states the current cost estimate. See
  `benchmarks/kit/README.md` for cost, pinned commits and how to add a
  competitor. Also fixed a bug found while testing it: `run_all.py` crashed
  printing its summary (stale `"heldout"` key).
- **Memory inspector:** `nomem inspect --db memory.db` serves a read-only,
  single-page browser UI (standard library only, no build step) over one
  store — browse messages per session, current and superseded facts,
  flagged conflicts, and ad-hoc search with scores. Every route is a `GET`;
  nothing it serves can change the store. Built on three new read-only
  `MemoryService` methods: `users()`, `sessions()`, `messages()`.
- **Docker image:** `Dockerfile` and `docker-compose.yml` package the HTTP
  API and MCP server for self-hosting; a GitHub Actions workflow builds and
  pushes `ghcr.io/saswattulo/nomem` on every release (tagged `latest` and
  the version), and checks the build on every PR that touches it.

## 0.7.0 (2026-12-13)

- **LoCoMo J re-measured after the robustness PRs:** NoMem search 74.2 ->
  **75.4**, `build_context()` 72.4 -> **74.9** (gpt-4o-mini judge, 1,000-token
  budget, same harness; Mem0 `infer=True` stays at 69.4, not re-run). Fixed
  a bug in `benchmarks/qa_bench.py` (missing `locomo_text` import) found
  while re-running it.
- **Server tenancy (opt-in):** `nomem serve
  --keys keys.json` gives each client its own key, bound to a tenant and a
  user or user prefix, read-write or read-only (`nomem keygen` makes them
  and stores only their SHA-256). A tenant's users are stored as
  `tenant::user_id`, so one key can no longer read or erase another
  tenant's or user's memory: with the old single key, naming a user in the
  body was enough. `--api-key` keeps working as an admin key.
- **Stored prompt injection:** the HTTP API and MCP server refuse
  `role: "system"` from clients (it came back as a system message on every
  later call; **breaking** for clients that stored system messages). Server
  contexts fence retrieved memories in a `<memories>` block marked as data,
  and new `nomem.guard` flags instruction-like text with rules ("ignore all
  previous instructions", chat markup, "reveal your system prompt", "don't
  tell the user"); 0 flags on the 5,882 LoCoMo turns. Every write records
  `metadata.provenance` and `metadata.instruction_flags`; hits carry
  `flags`. `NoMem(guard_memories=True)` opts in from Python (default off, so
  benchmark contexts are unchanged).
- **One slow call no longer blocks every user:** `MemoryService` takes a
  per-user lock (plus a store lock only while the store isn't thread-safe),
  a call that waits past `lock_timeout` gets `ServiceBusy` / HTTP 503
  instead of hanging, `/health` reports lock waits and holds (`degraded`
  when stuck), clients get a 30 s socket timeout, and the body cap drops
  from 5 MB to 1 MB (`--max-body`). Cached sessions are capped
  (`max_cached`, LRU) instead of growing with every user.
- **Input checks:** `max_tokens: "abc"`, `timestamp: 1e20`, `max_tokens:
  100000000` and similar now get `400 {"error", "code": "invalid_input",
  "field"}`; every error has a `code`, and 500s no longer echo Python
  exception text.
- **Deletion from the servers:** new `DELETE /v1/messages/{id}` and MCP tool
  `forget_memory` (opt-in, `--allow-forget`); `MemoryService.forget()` and
  `clear()` now scrub deleted text from the file by default (`scrub=False`
  or `--no-scrub` to skip).
- **MCP over HTTP/SSE:** `nomem mcp --transport streamable-http --api-key K`
  requires `Authorization: Bearer K` on every request.
- **Schema version and migrations:** SQLite stores record their layout in
  `PRAGMA user_version` (now 1; 0 is a store from 0.6 or earlier, upgraded
  on open). Layout changes are numbered steps in `nomem.store.MIGRATIONS`
  that run in order in one transaction, and a file from a newer NoMem is
  refused with a clear error instead of being misread.
- **Script-aware fallback counter:** new `ScriptCounter` estimates tokens
  per writing system (English words, digit groups, one per CJK or Indic
  character, other alphabets, code symbols, emoji) and adds a 10% margin.
  It replaces `ApproxCounter` as the fallback when tiktoken is missing:
  4 characters per token counted 947 Japanese characters as 288 tokens, so
  a "1,000-token" context could be 2-3x over. `ApproxCounter` is unchanged
  (the benchmarks still use it). On English it counts about 17% more than
  `ApproxCounter`.
- **Many processes on one SQLite file:** file stores now open in WAL mode
  with `busy_timeout = 5000`, `add()` takes the write lock up front
  (`BEGIN IMMEDIATE`) and retries if the file stays locked. 16 processes x
  300 writes lost 7 messages before and lose none now. `forget()` and
  `scrub()` checkpoint the WAL so deleted text leaves the log at once.
- **No crash offline with tiktoken installed:** `NoMem()` and `nomem serve`
  raised when tiktoken could not download its encoding file (no network or
  a proxy). `default_counter()` now falls back to the approximate counter
  with a warning on any error; `TIKTOKEN_CACHE_DIR` points tiktoken at a
  local copy.
- **Long messages no longer stall:** a 72 KB unpunctuated message took
  ~49 s to add and ~22 s for each later `build_context` that retrieved it,
  because date rules rescanned the whole text for every weekday or
  "yesterday". The sentence read around a date is now at most 200
  characters each side, and entities, facts and dates come from the first
  64 KB of a message (it is still stored and keyword-indexed whole). 72 KB
  now takes 0.5 s to add and 0.2 s to read.
- **Thread safety:** one `NoMem` (or several on one store) can be shared
  across threads. Every public method takes the store's reentrant lock, and
  `add()` writes the message and all its indexes in one transaction that is
  rolled back if anything fails, so no message is left without annotations
  or missing from keyword search. Stores carry `thread_safe = True`. Before:
  8 threads x 200 `add` + `build_context` raised ~300 errors and left
  messages unsearchable.
- **Property, fuzz and stress tests:** new `tests/test_properties.py`
  (Hypothesis: the token budget is never exceeded, same input gives the same
  output, Unicode normalisation is stable, erased text is gone from the
  file), `tests/test_fuzz_inputs.py` (odd text and timestamps, failed adds,
  very long inputs) and `tests/test_stress.py` (threads, processes and the
  service; marker `stress`, skipped by default). A nightly workflow runs
  them; `pip install "nomem-ai[dev]"` now includes Hypothesis. They found
  three bugs: millisecond timestamps crashing `add()` (fixed above), and two
  quadratic date scans on very long texts (still open, marked as expected
  failures).
- **Millisecond timestamps:** `add(timestamp=...)` now rejects a value
  dates can't be computed from (milliseconds, NaN, infinity, beyond year
  9999) with a clear `ValueError` before writing anything. Before, a
  JavaScript-style millisecond timestamp crashed `add()` and left a
  half-indexed message behind.
- **Negation, hedges and other people's facts (ConText-style, no LLM):**
  new `nomem.scope` reads each clause for negation (with scope ending at
  "but", "however" or a clause boundary, and pseudo-negations such as "not
  only" excluded), hypotheticals, hedges, who the fact is about, and
  one-off occasions. "I don't work at Google anymore, I joined Stripe" now
  closes `employer: Google`, opens `employer: Stripe` and links a conflict;
  "I'm not vegetarian any more" closes `diet`. Hypotheticals ("If I get the
  job, I will move to Berlin") and other people ("My sister isn't vegan")
  write no fact; hedged statements ("I think ...") don't change facts and
  lower update confidence.
- **Safety slots:** new `medication`, `intolerance` and `accessibility`
  slots join `allergy` and `diet` as safety slots: closing one always links
  a visible conflict, and a hedged negation ("maybe I'm not allergic to
  cats") links one but keeps the fact. Also new: a `relationship` slot and
  "I joined <Name>" for `employer`.
- **Negation detector:** "I don't have a car anymore" links to an earlier
  "I have a car" (conflict kind `negation`, `ConflictConfig(negation=True)`).
- **More update verbs:** "pushed to", "got promoted", "the Samsung died".
- New negation set in `updates_bench.py` (36 + 36 dev, 20 + 20 sealed):
  sealed held-out 2 -> **19 of 20 caught, 0 of 20 false flags**; the older
  sealed set (now dev4) 21 -> 25 of 30; older sets and LoCoMo flags (3 in
  5,882 turns) unchanged.
- **Unicode-correct text handling:** what NoMem indexes and hashes is now
  NFKC-normalised, case-folded and stripped of zero-width and bidi control
  characters (new `nomem.textnorm`, standard library only); stored text is
  unchanged. Words of any script keep their combining marks, accented names
  are whole entities ("José vive en Málaga" -> `josé`, `málaga`, was `jos`),
  Chinese/Japanese/Thai are searched by character pairs, and the FTS5 tables
  use `unicode61 remove_diacritics 2` with marks as token characters (Hindi
  words were split at every vowel sign). Fixes a bug where every Hindi,
  Japanese or emoji-only message had the same duplicate keys, so search
  collapsed different messages into one; stores written before are covered
  without re-indexing. `add()` flags hidden characters and Latin/Cyrillic
  look-alikes in `metadata["text_flags"]`. Older SQLite stores rebuild their
  keyword tables once on open; Postgres stores index new messages the new
  way (re-add older non-Latin messages to re-index them). English results
  are unchanged: on LoCoMo every top-10 search and every context is
  identical to 0.6.0. No LLM.

## 0.6.0 (2026-12-07)

- **Contradiction rules, third round:** counts in words ("two cars" = "2
  cars"), ordinals ("7th floor"), lower-camel-case and handle-like names
  ("iPhone", "nightowl42") and "last Thursday of the month" are now values;
  more change cues ("transferred", "upgraded", "went up", "raised", "traded
  in", "from next week" ...); "these days" / "nowadays" can carry a one-word
  swap; endings ("I quit X", "I stopped X", "I sold the X") link to the
  earlier present-tense statement about X. Two new guards: "also"/"another"
  adds rather than replaces, and "piano practice" vs "swimming practice" are
  different things. Fresh held-out set (30 updates, 30 controls, committed
  before the changes): 14 -> **21 of 30 caught, 0 false flags**. LoCoMo
  pairs flagged unchanged (3 in 5,882 turns). No LLM.
- **Latest-mention labels (opt-in):** `NoMem(update_labels=True)` shows
  retrieved memories oldest to newest and marks, among those that share the
  question's topic on different days, the newest `(latest mention of this)`
  and the rest `(earlier mention; a later one exists)`. Rules only
  (`nomem.updates`). Off by default: with gpt-4o-mini, LongMemEval
  knowledge-update questions rose 75.6 -> 84.6 but multi-session counting
  fell 66.2 -> 63.2 and LoCoMo open-domain 46.9 -> 42.7; overall LoCoMo 74.2
  -> 73.8, LongMemEval 76.0 -> 76.8 (neither significant).
- **Optional reranker:** `NoMem(reranker=CrossEncoderReranker())` (new
  `nomem.rerank`, `pip install "nomem-ai[rerank]"`; `nomem serve/mcp
  --rerank`) rescores the first pass's top 50 matches with a small
  cross-encoder (`cross-encoder/ms-marco-MiniLM-L6-v2`, int8 ONNX, 22M
  parameters, no LLM) and blends its order with the first pass's. The int8
  build for the CPU is picked automatically. If the model fails, search keeps
  the first-pass order and warns. Off by default. LoCoMo (Model2Vec):
  context recall 77.1 -> 80.5, R@5 63.8 -> 68.2, every category up, about
  190 ms per query. LongMemEval (470 q): context recall 83.6 -> 85.9, about
  800 ms per query (longer turns).
- **Postgres store:** `pip install "nomem-ai[postgres]"`, then pass a
  `postgresql://` URL wherever a SQLite path goes (`NoMem(db=...)`,
  `MemoryService`, `nomem serve --db`, `nomem mcp --db`), or build a
  `PostgresStore(dsn, schema="nomem")` to share. SQLite stays the default.
  Keyword search is BM25 computed in SQL with FTS5's formula, word splitting
  and Porter stemming, so scores match SQLite's; vectors use pgvector when the
  extension is available (exact search in the database), else bytes searched
  in memory. `erase_user()` ends with `VACUUM FULL` on NoMem's tables.
  `benchmarks/run_all.py --postgres URL` runs the benchmarks on it. No model
  is involved. See `docs/postgres.md`.

## 0.5.0 (2026-12-06)

- **Day-anchored week labels and named-date boost (PR 28):** week labels
  are anchored to the message's own day, and a question that names a date
  boosts messages dated then (`RetrievalConfig.time_match_boost`). LoCoMo J
  (packed search) 73.3 -> 73.8.
- **Developer:** a complexity check in CI (radon/xenon, no function worse
  than grade C), six of the most complex functions split up, and a
  `CONTRIBUTING.md`.
- **MCP server in one line:** `uvx nomem-mcp` starts NoMem's MCP server with
  no install step (`claude mcp add nomem -- uvx nomem-mcp`, or
  `{"command": "uvx", "args": ["nomem-mcp"]}` in Claude Desktop, Cursor and
  Windsurf). `nomem-mcp` is a new thin PyPI package that depends on
  `nomem-ai[mcp]` at the same version; its memory defaults to
  `~/.nomem/memory.db`. The server is listed in the official MCP Registry as
  `io.github.saswattulo/nomem` (`server.json`); the publish workflow uploads
  both packages and then publishes to the registry with GitHub OIDC.
  `--db` now expands `~` (JSON client configs pass it literally) and creates
  the folder. The server reports NoMem's version to clients on `mcp` 2.x.
  `scripts/check_versions.py` checks every version string agrees.

- **Captions for shared photos and files:** `add(..., caption=...)` (also
  `"caption"` on `POST /v1/messages` and the MCP `remember` tool) stores a
  description of something shared with a message, such as a photo's
  description, alt text or a file name, after the text as `[attached: ...]`.
  Search finds it and the agent reads it. The LoCoMo harnesses now pass each
  turn's photo caption (`blip_caption`, never the annotators' `query`), as
  Mem0's and Letta's own LoCoMo harnesses do; `--no-captions` reproduces
  earlier runs. On LoCoMo (Model2Vec, 1,000 tokens), questions whose full
  answer appears in the context rise from 905 to 923 of 1,539; on the 61
  questions whose answer is only in a photo, from 8 to 33. Evidence-turn
  context recall moves 77.1 -> 76.8, because captioned turns are longer.
- **Neighbour-aware indexing:** a short reply ("Three times a week; it keeps
  us on track.") is now found through the turn it answers. Each turn's
  neighbours' words are indexed apart (`near_fts`, a new `near` ranker at
  weight 0.95, scaled by the best direct keyword hit so a turn that says the
  words itself stays first), and each stored vector mixes in half the
  embedding of the neighbours' text (`Embedder.neighbour_weight`, 0 turns it
  off). Only short exchanges link: a turn and its neighbour must each be at
  most 400 characters, as long answers blurred the turns around them on
  LongMemEval. Kept current on `add`, `forget` and `erase_user`; older stores
  are indexed once when opened. LoCoMo context recall (Model2Vec) 77.1 ->
  80.3; LongMemEval (470 q) unchanged at 83.6. See `benchmarks/TRAJECTORY.md`
  step 14.
- **Dates follow tense:** "on Friday", "this Friday" and a bare weekday
  ("See you Friday!", "I went for a check-up Monday") now resolve forward for
  plans ("I'll", "going to", "is on", "how about") and back for retold events,
  instead of always to the past one. Also labelled now: "last Fri" / "last
  Tues", "on the 15th", "August last year", "for 3 years now" (since about
  2020), "left my job after 3 years" (from about 2019), and "a year ago" to
  the month ("about October 2022"). No LLM. On LoCoMo temporal questions,
  the share whose evidence turn reaches the 1k-token context with the gold
  date resolved rose from 80.8% to 86.2% with packed search (held-out
  conversations 5-9: 77.5% to 84.7%). Single-hop evidence in context moved
  by -0.5 to 0 points; other categories unchanged. Judged LoCoMo J
  (gpt-4o-mini, 1k tokens): packed search 73.8 -> 74.2 (temporal 74.8 ->
  77.0, vs Mem0 `infer=True` 75.4), `build_context` 72.3 -> 72.4 (temporal
  74.5 -> 75.7). Docs and the results chart updated.

- **Erase a user:** `NoMem.erase_user()` and `MemoryService.erase_user(user_id)`
  delete everything stored for a user in every session, pinned facts
  included, and scrub the file so none of their text can be read back from
  it. Stores now open with SQLite `secure_delete` on, so `forget()` zeroes
  deleted text too; `forget(..., scrub=True)` and `SQLiteStore.scrub()` also
  rebuild the keyword index and `VACUUM`. Before this, deleted messages and
  their index terms stayed readable in the file's free pages.
- **Erase over HTTP and MCP:** `DELETE /v1/users/{user_id}` on `nomem serve`,
  and an `erase_all_memories` MCP tool, off unless `nomem mcp --allow-erase`
  and requiring `confirm="erase everything"`.
- **Fix:** the named-date boost (`RetrievalConfig.time_match_boost`) was
  dropped from `Retriever.search` when the complexity refactor and the
  temporal changes were merged together, so it had no effect and its test
  failed on main. It is back, in its own helper; LoCoMo retrieval matches the
  temporal branch exactly (rules only R@5 61.5, context recall 73.9).
- **Docs:** the landing page now leads with LoCoMo against Mem0 with its LLM
  (`infer=True`), shows both Mem0 modes, and gives 95% intervals on every
  answer-accuracy score (`benchmarks/bootstrap_ci.py`, paired bootstrap, no
  LLM calls). Latency numbers are the on-disk ones everywhere, each results
  table says which version and date it ran on, and the "Thirty seconds"
  example now sets its dates and is checked by a test.

## 0.4.0 (2026-12-01)

Highlights: cross-session recall (`scope="user"`), rule-based date
resolution, scaling to 100k messages, score fusion retrieval, framework
adapters and `forget()`. Still no LLM inside NoMem. LoCoMo J (gpt-4o-mini,
1,000 tokens): 73.3 packed search, 72.0 `build_context`, vs real Mem0
(`infer=True`) 69.4.

- **Scale to 100k messages:** measured on one user with 100,000 real
  LongMemEval turns (`benchmarks/scale_bench.py`, see `docs/scaling.md`):
  `search` p50 93 -> 34 ms, `build_context` 215 -> 55 ms, peak RSS of a
  reading process 1,310 -> 252 MB, first query after opening 3.2 -> 0.6 s,
  writes no longer slow down as the store grows (59 -> 135 msg/s at 100k).
  Retrieval results are unchanged. How: user-wide keyword search takes the
  store-wide BM25 top-k and filters by user with primary-key lookups (exact,
  with a fallback); new stores give each FTS row its message id as rowid so a
  session's search seeks its id range; entity and session lookups seek their
  indexes; conflict markers are read once per query; vectors are one float32
  matrix per scope, streamed from SQLite.
- **Vector index:** `nomem.ann.VectorIndex` and `IndexConfig` (pure numpy, no
  new dependency). Exact scan below 200,000 vectors; an IVF index above it
  (recall@10 against exact 0.97-0.99, 2x faster at 200k, 2.5x at 1M). Set it
  per embedder: `Model2VecEmbedder(index=IndexConfig(...))`;
  `similar(..., exact=True)` forces a full scan.
- **Dates resolved, with rules:** a new `nomem.temporal` module resolves
  relative time expressions ("yesterday", "last Friday", "two weeks ago", "a
  few days ago", "last August", "last summer", "earlier this month", "in two
  weeks", "between August 11 and 15") against each message's own timestamp.
  Retrieved memories now show the date next to the words: "I went to the
  support group yesterday (7 May 2023)". The stored text is unchanged
  (`Message.dated_content` gives the labelled text; `NoMem(resolve_dates=False)`
  turns it off). The same rules feed the time index. A question that asks for a
  time ("When did ...") multiplies the score of turns that name one by 2
  (`RetrievalConfig.when_time_boost`). No model is involved. LoCoMo temporal
  questions with the gold answer in the 1,000-token context (LLM-free proxy):
  `build_context` 35.5% -> 59.8%, packed search 36.1% -> 60.4%; other
  categories unchanged. Temporal evidence R@5 65.0 -> 70.7 (keyword) and
  66.2 -> 72.3 (Model2Vec). LoCoMo J (gpt-4o-mini, 1,000 tokens): temporal
  68.5 -> 74.8 (packed search) and 68.2 -> 74.1 (`build_context`), against
  real Mem0's 75.4; overall 72.1 -> 73.3 and 70.7 -> 72.0.
- **Cross-session recall:** `NoMem(scope="user")` (or `scope="user"` per
  call on `search()`, `search_hits()` and `build_context()`) searches every
  session of the user, not only the current one; the recent window stays the
  current session's. Memories from another session are marked
  `other session`, `Message.session_id` says where each was said, and
  neighbouring-turn context never crosses a session boundary. The default
  stays `scope="session"`, so existing code behaves as before.
  `MemoryService`, `MemoryToolkit` and every adapter take `scope=`; the HTTP
  API takes `"scope"` on `/v1/context` and `/v1/search`; `nomem serve` and
  `nomem mcp` take `--scope user` (`$NOMEM_SCOPE`). New
  `benchmarks/cross_session_bench.py` splits LoCoMo and LongMemEval into one
  session per source session and asks from a new one: `scope="user"` matches one big session
  (LoCoMo R@5 59.7 vs 59.6, LongMemEval turn R@5 72.0 vs 72.0, rules only;
  62.2 vs 62.3 and 78.7 vs 78.7 with Model2Vec), where the old scope finds
  1-2%. New indexes on `entities(user_id, entity)`, `times(user_id, t_start)`
  and `messages(user_id, created_at)` keep user-wide reads indexed. No LLM
  involved.
- **Real Mem0 measured:** `qa_bench.py` and `lme_qa_bench.py` add a
  `mem0-infer` system (Mem0 OSS with `infer=True`, gpt-4o-mini fact
  extraction on every `add`) and `--batch` (OpenAI Batch API for answering and
  judging). LoCoMo J: real Mem0 69.4 vs NoMem 72.1 (packed search) and 70.7
  (`build_context`); Mem0's ingest cost $2.34. Earlier Mem0 rows are now
  labeled `infer=False`.
- **build_context retrieves more:** it now considers 30 matches instead of 5
  (`retrieval_top_k`), retrieval may stretch to 90% of the budget
  (`archival_max_ratio`, was 0.8), and dates read "9 June 2023" instead of
  "9 Jun 2023". `search()` still returns 5 by default. LoCoMo J 62.5 -> 70.7
  (packed search 72.1), LongMemEval 70.0 -> 74.2 (76.0), gpt-4o-mini, 1,000
  tokens. `build_context` p50 roughly doubles, to about 9-12 ms.
- **Docs:** a short README; benchmarks, the Mem0 comparison and the design
  rationale and roadmap now live in their own pages (`docs/benchmarks.md`,
  `docs/comparison.md`, `docs/research.md`), with the measured answer
  accuracy added.
- **Assistant cue:** a question about what the assistant said ("the
  restaurant you recommended", "in our previous conversation") now favours
  assistant turns (x1.6) and lifts the reply next to a matching user turn.
  LongMemEval single-session-assistant turn R@5 82.1% -> 89.3% on all 56
  such questions (Mem0 OSS on the same 56: 85.7%), with Model2Vec; nothing
  else moves, since the cue fires on no other LongMemEval or LoCoMo question.
  `RetrievalConfig(assistant_cue_boost=1.0)` turns it off.
- **Score fusion** replaces rank-only RRF: keyword and vector add their
  scores, long turns get a mild length penalty, and the neighbour lift only
  goes to turns in the same role. LongMemEval turn R@5 57.1% -> 77.7% (Mem0
  OSS on the same harness: 69.0%), LoCoMo R@5 58.6% -> 62.3%, with
  Model2Vec. Keyword only: 55.2% -> 72.0% and 56.8% -> 59.6%.
  `RetrievalConfig.legacy()` keeps the old ranking.
- **Fix:** search in one session could return another session's message
  through the slot (facts) ranker.
- **Robustness:** a failing embedder no longer drops the message or breaks
  search (it warns and falls back to keywords); stored vectors of another
  size are skipped; NaN vectors, very long queries and bad
  `RetrievalConfig` values are handled.
- **Framework adapters** in `nomem.integrations`, each an optional extra:
  Claude API (`AnthropicMemory`: context for `messages.create`, tools, a
  `tool_use` handler, tool-runner tools), OpenAI Agents SDK (`NoMemSession`,
  `memory_tools`), LangChain (`NoMemChatMessageHistory`, `NoMemRetriever`,
  `memory_tools`), LangGraph (`NoMemStore`, a `BaseStore`; `NoMemGraphMemory`),
  LlamaIndex (`memory_tools`, `NoMemMemoryBlock`) and CrewAI (`memory_tools`).
  All share `MemoryToolkit`: the MCP server's tools, which never raise into
  the agent loop.
- **Forgetting.** `NoMem.forget(ids)` and `forget_session()` delete messages
  with their index entries, vectors, facts and conflict links;
  `MemoryService.forget()` and `clear()`.
- Text-only logo (thin `nomem` over a budget bar): `nomem logo`, the README,
  the docs, and a startup banner for `nomem serve` and `nomem mcp`
  (`--quiet` to skip).
- Budget readouts: `explain()` now opens with a token gauge and a budget map
  (one cell per 1/30th of the budget, by core, facts, retrieved, summary and
  recent turns); `ContextResult.usage()`, `gauge()` and `budget_map()`; the
  HTTP `/v1/context` response includes `usage`.
- NoMem vs Mem0 comparison page in the docs.

## 0.3.0

- **Packaging.** Published on PyPI as `nomem-ai` (the name `nomem` is taken
  by an unrelated project); `import nomem` is unchanged. New extras: `mcp`,
  `all`, `docs`.
- **HTTP API.** `nomem serve`: a JSON API on the standard library only, with
  optional bearer-token auth.
- **MCP server.** `nomem mcp`: `remember`, `recall`, `search_memory`,
  `list_facts`, `pin_fact` and `list_conflicts` tools for Claude Desktop,
  Claude Code and other MCP clients. Works with `mcp` 1.x and 2.x.
- **`MemoryService`.** Many users and sessions over one SQLite file, thread
  safe, JSON-ready results.
- **Docs site** at https://saswattulo.github.io/NoMem/.
- **Flexible archival slice.** `archival_max_ratio` (default 0.8) lets
  retrieved memories stretch past the 30% slice for a direct match.
  LongMemEval context recall 41.1% to 50.0% (rules only).
- **LongMemEval** retrieval benchmark.
- CI on Python 3.10 to 3.13, and a trusted-publishing release workflow.

## 0.2.0

- **Contradictions.** Slot, frame, update-cue and wording-change detectors;
  both memories kept and shown with a `[CONFLICT: ...]` marker.
- **Hybrid retrieval.** Keyword, entity, time, slot, vector and context
  rankers fused with Reciprocal Rank Fusion; importance prior; near-duplicate
  collapsing.
- **Facts.** Bi-temporal slot facts with supersession; Known-facts card.
- **Optional vectors.** `Model2VecEmbedder` (potion-base-8M) by default.
- **Extractive compactor**, rule-based annotations, benchmark harness.

## 0.1.0

- Token-budgeted working memory, SQLite persistence, user and session
  scoping, FTS5 archival search, full transparency log.
