# Timeline: the problem, the decision, and how the project got here

This is restructured, narrative source material for a chronological blog
series (problem -> solutions -> milestones), drawn from `docs/decisions.md`
(the authoritative, dated decision log — read that file for the complete,
unabridged record) and `CHANGELOG.md` (for version numbers and dates). It
retells the same facts as prose grouped by theme and time, rather than
duplicating the decision log's own entries verbatim.

## Part 1: the problem

Agents forget everything between calls. The popular fix — used by Mem0 (in
its default mode), Zep and Letta — is to call an LLM on everything you
store: Mem0 sends every new message to an LLM that extracts "facts" and
merges them into existing memories; Zep runs an LLM over stored text to
build a knowledge graph; Letta lets the agent's own model edit its memory
directly.

Three structural problems with that approach motivated NoMem:

1. **A model call on every write is slow and costs money.** Measured
   directly against Mem0: `infer=True` takes about 1.4 seconds per `add`
   (p50) and $0.77 per 1,000 adds with gpt-4o-mini (see
   [04-benchmarks.md](04-benchmarks.md)).
2. **It stores a paraphrase, not what was actually said.** The original
   wording is replaced by an LLM's summary of it; any extraction mistake is
   then permanent, because the source text is gone.
3. **It decides what matters before anyone has asked a question.**
   Extraction at write time is a bet on what will be relevant later. A
   wrong bet means the detail is simply unavailable when it turns out to
   matter.

NoMem's answer, stated as a standing design principle from the start
(`docs/decisions.md`, 2026-11-28): **store verbatim, index richly, decide at
read time.** No generative model anywhere in the pipeline — rules, hashes,
classical information retrieval, and optionally a small (non-generative)
embedding model. Contradictions are surfaced with both versions and their
dates rather than silently resolved, because a rule can't be certain which
statement is right (2026-11-27). The core package has zero dependencies.

## Part 2: the core engine (July-September 2026)

The underlying engine predates the November "go LLM-free, properly" sprint
below: a token-budgeted SQLite store with a transparent decision log (M1, 3
July 2026), archival retrieval wired into `build_context` (M2, 4 July), and
early budget/retrieval fixes through September. At this stage it used FTS5
keyword search only: LoCoMo search recall@5 was 50.9%.

## Part 3: going LLM-free, properly (27-28 November 2026)

PR #1 turned the engine into the project it is today: a benchmark harness,
rule-based message annotation, slot-fact extraction, hybrid retrieval, an
*extractive* compactor (never generative), and optional embedders, released
as 0.2.0. From there, in quick succession: tuning the vector ranker for
Model2Vec (PR #2); flagging contradicting memories without an LLM for the
first time (PR #3); catching plural, weekday-schedule and wording-change
contradictions, validated on a fresh held-out set — 11/25 caught rising to
19/25 with 0 false flags (PR #4); and a LongMemEval retrieval benchmark (PR
#5).

By 28 November, NoMem was packaged as `nomem-ai` on PyPI (0.3.0, PR #7 —
`nomem` was already taken by an unrelated project), with an HTTP API, an
MCP server, a CLI and a docs site. The first head-to-head with Mem0 (PR #8,
neither system using an LLM) surfaced a real weakness: NoMem trailed on
LongMemEval turn recall (57.1% vs. Mem0's 69.0%). The cause turned out to be
the fusion method — rank-only Reciprocal Rank Fusion let long turns that
merely repeated a query word outrank short turns that were semantically
correct. Switching to score fusion (summing calibrated scores instead of
ranks) plus a long-turn penalty (PR #12, 28 November) took LongMemEval turn
recall@5 from 57.1% to 77.7% and LoCoMo from 58.6% to 62.3% — the largest
single retrieval-accuracy gain in the project's history, larger than any
embedding-model change.

## Part 4: proving answer accuracy against Mem0 (29-30 November 2026)

Recall is a proxy; the number that matters is whether an agent actually
answers correctly. PR #13 built an LLM-judged answer-accuracy harness using
*Mem0's own* answer and judge prompts (so the comparison couldn't be
accused of favoring NoMem's framing), and PR #14 added a rule that detects
questions asking what the assistant said, boosting assistant turns'
retrieval scores. The first measured "J" score (PR #15, 29 November): NoMem
72.1 vs. Mem0 `infer=False` 60.9. PR #16 extended this to LongMemEval: 76.0
vs. 70.4. PR #19 found and fixed a gap in `build_context()` — it only
considered the top 5 matches, trailing plain search by 10 points — raising
it to 30 candidates with a stretchable budget slice, which moved LoCoMo J
from 62.5 to 70.7.

The pivotal measurement of this phase, and arguably of the whole project,
was PR #21 (30 November): **real Mem0 `infer=True` measured on LoCoMo for
the first time: 69.4.** This is the number NoMem has been benchmarked
against ever since. It also revealed where Mem0's LLM pipeline actually
won: temporal questions, 75.4 to NoMem's 68.5. Mem0's LLM rewrites "I went
yesterday" into a fact with a real date at write time; NoMem's stored text
still said "yesterday," which is useless once enough time has passed.

## Part 5: closing the temporal gap without an LLM, and scaling (1 December 2026)

Staying true to the no-LLM rule, the fix was regex-based: resolve relative
dates against each message's own timestamp and show the resolved date next
to the original words, never replacing them (`nomem.temporal`, PR #23).
Temporal accuracy rose from 68.5 to 74.8 immediately, and later to 77.9 with
tense-aware weekday resolution (Part 6). The same day, PR #22 added
cross-session recall (`scope="user"`, opt-in) and PR #24 addressed scaling
to 100,000 messages, introducing the IVF vector index above 200,000 vectors
per scope — profiling showed the vector search itself was never the
bottleneck (an exact scan of 100k vectors takes 2-3 ms); the slow parts were
SQLite query patterns that grew with store size. 0.4.0 shipped the same day
with cross-session recall, rule-based dates, the scaling work, score fusion
and `forget()`. PR #27 (2 December) added a cyclomatic-complexity gate
(radon/xenon, capped at grade C) to CI.

## Part 6: an outside critique, and bottom-up failure analysis (2-6 December 2026)

An outside review of the repository and docs on 2 December raised 22
points. Several led directly to changes: erasure wasn't actually real (a
"deleted" message's text was still readable in SQLite's free pages — fixed
in PR #31 with `erase_user()`, `secure_delete`, and a test that reads raw
file bytes); numbers had drifted between pages with no confidence intervals
(fixed in PR #29, which also moved the headline comparison to Mem0
`infer=True`); and the landing-page example wasn't reproducible (fixed and
now tested). The project's response to outside criticism — verify each
point against the code, fix what's real, document the rest as an honest
caveat — set the tone for how the docs still present limitations today (see
[04-benchmarks.md](04-benchmarks.md)'s caveats section).

On 5 December, instead of reading retrieval papers for ideas, the team
sorted NoMem's 403 wrong LoCoMo answers by cause. The result: 155 (38%) were
cases where the evidence turn wasn't in the top 100 search results at all;
79 of 237 missing-evidence turns shared no word with the question after
stemming, and most of those were short replies or photo captions. This
produced a concrete, prioritized plan — neighbor-aware indexing, caption
indexing, an optional reranker, context ordering — that proved more
actionable than the earlier, papers-first research pass. Within the next
day: neighbor-aware indexing for short exchanges (PR #33, LoCoMo context
recall 77.1 -> 80.3), caption indexing for shared photos/files using the
dataset's own captions (PR #34, not the annotators' questions, to avoid
leaking answers), an optional cross-encoder reranker shipped off-by-default
(PR #35, later released in 0.6.0), and opt-in latest-mention labels (PR
#36) that help knowledge-update questions but hurt counting questions
enough that the net effect isn't significant — hence opt-in. Tense-aware
weekday resolution (PR #32) pushed temporal accuracy to 77.9, finally ahead
of Mem0's 75.4 (within noise). 0.5.0 shipped 6 December with `uvx
nomem-mcp` and the MCP Registry listing, captions, neighbor indexing,
tense-aware dates and erasure.

## Part 7: hardening instead of chasing new headline numbers (7-13 December 2026)

By 7 December the headline "J" score had stopped moving and the Mem0
`infer=True` re-run was deliberately parked (it only matters once the next
retrieval gains land, and it costs real money each time). Attention shifted
to correctness and robustness, checked with free retrieval metrics and
fresh sealed held-out sets rather than new paid runs: a third round of
contradiction rules (PR #40, sealed held-out 14/30 -> 21/30, 0 false
flags); negation-aware scope detection modeled on ConText/NegEx from
clinical NLP, plus safety slots for allergies and medications (PR #42,
sealed held-out 2/20 -> 19/20, 0 false flags); Unicode-correct text
normalization so non-Latin scripts and emoji-only messages stop colliding
in search while English results stay byte-for-byte identical (PR #43);
property, fuzz and nightly stress testing that found three real bugs (PR
#44); and thread safety, WAL mode, bounded date-rule scans and offline
startup (PR #47). 0.6.0 shipped 7 December (Postgres as an optional store,
the reranker, update labels, contradiction rules round three).

After this robustness work landed, the team re-measured the LoCoMo
headline to confirm it hadn't cost accuracy (PR #51, 12 December): it
hadn't — NoMem search rose from 74.2 to **75.4**, `build_context()` from
72.4 to **74.9**, widening the lead over Mem0 `infer=True` (still 69.4,
not re-run) from +4.7 to +6.0 points. 0.7.0 shipped 13 December with the
negation rules, Unicode handling, opt-in server tenancy with per-tenant API
keys and a prompt-injection guard for retrieved memories, and the breaking
change of HTTP/MCP servers refusing `role: "system"` messages from clients.

## Part 8: product surface and reproducibility (14-17 December 2026)

With the core engine and its accuracy numbers now considered stable, work
turned to product surface and to making the benchmark claims independently
checkable: a memory inspector (`nomem inspect`, a read-only, single-page,
stdlib-only browser UI — PR #58); a Docker image published to
`ghcr.io/saswattulo/nomem` on every release (PR #57); a reproducible
benchmark kit (`benchmarks/kit/`) that pins the LoCoMo and LongMemEval
dataset commits, provides a single entrypoint and Dockerfile, and gates the
paid answer-accuracy stage behind an explicit cost-acknowledgment flag (PR
#59); and a thin, typed JS/TS HTTP client (`packages/nomem-sdk`) for `nomem
serve`, deliberately not re-implementing any retrieval or conflict logic in
TypeScript (PR #60). This agent-facing documentation set
(`content/docs/`) is itself part of that same push toward keeping the
project's claims easy to verify and reuse.

## Recurring lessons (useful as post material on their own)

- **You don't need an LLM to store memories; you need one to *use* them.**
  The agent's own model already reads the context at inference time.
  Spending a second model call per write to pre-digest the text bought
  Mem0 no accuracy advantage in these benchmarks — verbatim storage plus
  good retrieval scored higher.
- **Write-time extraction is a bet on what will matter later; read-time
  ranking doesn't have to be.**
- **Look at your own failures before reading papers.** Sorting wrong
  answers by cause produced a more actionable plan than a literature
  review did.
- **Fusion method mattered more than the embedding model.** Changing how
  scores combine moved recall by 20 points; swapping embedders moved it by
  a few.
- **Most of "scaling" turned out to be SQLite query patterns, not
  vectors.** An exact vector scan over 100k vectors is a few milliseconds;
  the slow parts were filters and lookups that grew with the store.
- **Dates are a retrieval problem, not only a reasoning problem.**
  "Yesterday" is meaningless a month later; a few hundred lines of
  date-resolution rules recovered what an LLM's rewriting gave Mem0 for
  free.
- **Held-out sets written before changing a rule-based system keep it
  honest** — the same discipline a train/test split provides for a learned
  model, applied to hand-written rules.

## Releases, for reference

| Version | Date | Highlights |
| --- | --- | --- |
| 0.3.0 | 28 Nov 2026 | First PyPI release as `nomem-ai` |
| 0.4.0 | 1 Dec 2026 | Cross-session recall, rule-based dates, 100k scaling, score fusion, framework adapters, `forget()` |
| 0.5.0 | 6 Dec 2026 | `uvx nomem-mcp`, MCP Registry, captions, neighbor indexing, tense-aware dates, erasure |
| 0.6.0 | 7 Dec 2026 | Postgres store, reranker, update labels, contradiction rules round three |
| 0.7.0 | 13 Dec 2026 | Negation-aware updates and safety slots, Unicode-correct text handling, opt-in server tenancy and injection guard, thread/WAL safety, schema migrations |
| 0.8.0 | 17 Dec 2026 | Memory inspector (`nomem inspect`), Docker image, reproducible benchmark kit, JS/TS SDK (`nomem-sdk`) |
| 0.9.0 | 22 Dec 2026 | Opt-in `deep_retrieval()` preset, budget-aware top-k, adaptive archival allocation, cost-aware packing, `strict_budget`; fixes for stale token-counter caching and bitemporal slot ordering; `content/docs/` agent-facing content set |
| 0.10.0 | 31 Dec 2026 | `guard_memories` defaults to `True` in `NoMem`, with the Known-facts card and working window now flagged, not just retrieved memories; the HTTP API, MCP server and `nomem inspect` refuse to bind a non-loopback host with no key instead of only warning; pinned facts and conflicts are capped per user (500 / 2,000); `deep_retrieval()` scored as actually shipped (77.92 J) and against `bge-small-en-v1.5` |

A one-off paid sweep on 21 December tried larger context budgets together
with deeper retrieval on LoCoMo (not a new default): J peaked at 78.5
(4,000-token budget, `retrieval_top_k=200`), regressing past that point —
see [04-benchmarks.md](04-benchmarks.md#opt-in-larger-budget-deeper-retrieval).
The best config now ships as the opt-in `NoMem.deep_retrieval()` preset
plus `archival_ratio="auto"` (not part of this sweep). Scored on its own
on 26 December: 77.92 J, 56.22 F1 — essentially flat vs. the 78.5 above.

A pasted external security/score audit, verified against the code line by
line before acting on it, drove 0.10.0's two behaviour changes: the library
had shipped with `guard_memories=False` by default (only `MemoryService`
turned it on), and the Known-facts card and working window were never
fenced or flagged at all, even when the guard was on — only the retrieved-
memories block was. Both default to on now, and the state card and working
window are flagged the same way. Separately, the servers only warned, never
refused, a non-loopback bind with no key — now a clean refusal, with
`--allow-insecure` as the explicit opt-out — and a write key could grow one
user's pinned facts or contradiction table without bound, now capped per
user with low-priority eviction, same as NoMem's existing budget philosophy.

For the complete, dated, unabridged decision history — including every
reversal and every "why" — see `docs/decisions.md`. For what was tried and
measured but ultimately dropped, see `benchmarks/TRAJECTORY.md`.
