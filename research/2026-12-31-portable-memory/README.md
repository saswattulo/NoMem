---
date: 2026-12-31
agent: ChatGPT (NoMem research thread)
area: retrieval
status: tried
related:
  - research/2026-12-31-retrieval-matrix/
  - research/2026-12-31-iterative-retrieval/
  - PR #100
summary: Synthetic language/domain profiles, typed bitemporal observations and bounded relation traversal. Known aliases and linked IDs help; arbitrary-language generalization and a new retrieval default remain unproven.
---

# Portable memory: optional language and domain profiles

## Executive decision

Keep one domain-neutral, deterministic memory engine. Optional, versioned profiles
should add vocabulary, locale date grammars, record schemas and typed relationship
rules, never substitute fabricated facts for raw messages. Do not enable these
prototypes by default. These are authored synthetic tests, not public domain
benchmarks, and not validated healthcare/legal/financial applications.

Source: NoMem v0.10.0, commit e084817b0b43c5903451e8b5cf1ad8fd97deef57.
Local CPU; Model2Vec 0.13.0 with cached potion-base-8M (hashes in the prior
iterative-retrieval manifest); ScriptCounter, not an exact provider tokenizer.
No LLM calls, $0 API spend. No QA accuracy, reader/judge score, or actual
provider-token cost measured. Baseline real LoCoMo/LME results are in the adjacent
retrieval-matrix report; this work does not change those results.

## 1. Retrieval matrix

705 separately generated query cases: 300 domain cases across general,
medical-record, legal-contract, finance-record and software-engineering data;
405 language cases across English, Hindi, Odia, Spanish, German, French, Mandarin,
Arabic, and romanized/codeswitched Hinglish. Each corpus has 12 stable synthetic
record IDs and 3–4 fields per ID. Values are fictitious strings, not clinical
recommendations or real personal information. One other tenant contains a duplicate
record identifier. The active session is empty while the relevant evidence is in
the target user's archived session. Queries include an explicit shared record ID.
Known synonyms were declared in the profiles **before execution** and intentionally
match the fixture's schema; novel paraphrases are deliberately outside the schema.

Five modes: native rules, native hashing, native Potion, profile fusion (exact
subject/concept matches then native candidates), profile strict (only exact matches
when found, otherwise native). Three budgets: 512, 1K, 4K; 10,575 context builds.
Fixed pool 200; native deep retrieval context assembly; no facts card. ScriptCounter
rather than ApproxCounter because of non-Latin scripts; counted tokens are estimates.
Memoized archival-line rendering within each build as in the adjacent experiment;
six concurrent corpus workers, so timings in the compressed rows are **not native
standalone service latency**. 210 native-vs-memoized exact parity checks passed
(text, messages, token counts, log). No counted overruns, no observed cross-user
reads, all per-corpus negative session-scope checks passed. The sidecar itself is
an in-memory scoped test object: the caller supplies only authorized messages.
It is not a production authorization or deletion implementation.

R@1 results at 1K (same ranking at each budget):

| Task | Cases | Rules | Hash | Potion | Profile fusion/strict |
|---|---:|---:|---:|---:|---:|
| Domain literal | 100 | 100% | 91% | 77% | 100% |
| Domain declared synonym | 100 | 32% | 34% | 33% | 100% |
| Domain novel paraphrase | 100 | 28% | 30% | 34% | 34% |
| Same-language literal | 81 | 100% | 98.8% | 92.6% | 100% |
| Same-language declared synonym | 81 | 43.2% | 45.7% | 50.6% | 100% |
| Same-language novel paraphrase | 81 | 30.9% | 27.2% | 35.8% | 35.8% |
| Cross-language declared synonym | 81 | 40.7% | 30.9% | 33.3% | 100% |
| Cross-language novel paraphrase | 81 | 33.3% | 34.6% | 35.8% | 35.8% |

At 1K, all modes achieved 100% context recall: the small corpora make evidence
recall saturated. R@1 and token use are the more informative comparisons here.
No evidence of general unsupervised cross-lingual entity matching: shared IDs are
a trusted integration assumption. The language profile matches configured aliases
and knows no translation beyond them. In particular, profile strict can miss
untagged/ambiguous evidence and must not be treated as authoritative.

| Scope (all variants) | Mode | Budget | Context recall | Mean estimated tokens |
|---|---|---:|---:|---:|
| Domain | Potion | 512 | 98.67% | 452 |
| Domain | Rules | 512 | 100% | 310 |
| Domain | Profile strict | 512 | 99.67% | 210 |
| Domain | Potion | 4000 | 100% | 1568 |
| Domain | Profile matched -> strict 512; otherwise Potion 4000 | mixed | 100% | 582 |
| Language | Potion | 512 | 100% | 443 |
| Language | Rules | 512 | 100% | 231 |
| Language | Profile strict | 512 | 100% | 229 |
| Language | Potion | 4000 | 100% | 1133 |
| Language | Profile matched -> strict 512; otherwise Potion 4000 | mixed | 100% | 510 |

Adaptive policy is a post-hoc paired replay of already measured rows (not another
benchmark); 200/300 domain and 243/405 language cases gated. About 62.8% and 55.0%
fewer estimated tokens compared with the Potion 4K corpus baseline. However
**fixed 512 rules already achieves the same context recall with fewer average
tokens than the gated policy**. Do not claim a general adaptive-budget win.
Profile fusion improves rank but, unlike strict, does not reduce candidate count.
Tight budget with trusted typed evidence may be useful; require realistic distractors,
independent unknown phrasing and same-cost comparisons.

## 2. Relation-guided multi-hop

90 synthetic cases (18 per domain, 30 each of 1, 2 and 3 traversable edges,
followed by one endpoint fact). Explicit IDs, configured directed predicates,
unrelated same-subject fields, decoys, cycles, bounded depth 3, up to 4 branches
per node and 24 visited nodes. Same K20 final candidate cap, budgets 1K/4K.
No gold used during traversal. Native Potion candidates appended as fallback.
Results at 1K (4K identical evidence counts here; these short contexts fit both):

| Mode | Macro candidate/context recall | All chain evidence packed | Avg tokens |
|---|---:|---:|---:|
| Native baseline | 73.2% | 45.6% | 576 |
| One edge | 79.4% | 57.8% | 576 |
| Two edges | 85.3% | 72.2% | 576 |
| Three edges | 100% | 100% | 575 |

Three-edge subgroup complete coverage 16.7% -> 100%. 720 context builds,
zero counted overruns, 20/20 graph abstention controls (ambiguous ID, missing
subject/concept, unknown subject). Timings overlap the profile matrix: indicative
only. Graph prototype is scoped to a pre-authorized message list and literal
record identifiers; no arbitrary free-text linking, coreference, extraction
precision, untrusted-input authorization, ambiguous alternatives, or exhaustive
relation semantics. A visited-node set suppresses alternate paths; that is a
limitation for provenance. Never assume a mentioned relationship constitutes a fact.
An integrator would supply validated typed relations, and core should retain source
message IDs and access scope.

Real LoCoMo baseline failure taxonomy (1,533 eligible questions, from adjacent
metric-only rows): of 282 multi-hop, 143 fully covered, 89 missing at least one
required candidate in R@200, 50 all candidate evidence retrieved but some not
packed. These are mutually exclusive context-failure buckets; gold may otherwise
appear in working memory. Candidate acquisition and evidence selection both matter.
A synthetic typed graph win is **not** a measured LoCoMo improvement.

## 3. Typed bitemporal observation index

One in-memory event structure across five domain labels. Caller-provided trusted
typed subject/field/value/effective time/recorded time/source/operation, immutable
observations, per-key cached event-time projection, as-of binary search. Current
facts are not used for historical queries. Same-time competing single-valued facts
and conflicting add/remove operations preserve ambiguity; set-valued facts allow
multiple values; backdated assertion/retraction, known-at cutoffs, idempotent
writes, erasure and isolation exercised. 110/110 handcrafted tests; 30,000 shuffled
observations, 500 keys, 10,000/10,000 correct warm valid-time lookups. P50 ~0.0011 ms,
P95 ~0.0018 ms (only in-memory pre-materialized lookup; not service latency). Check
results JSON for write/projection cost. Known-at reads filter and rebuild on every
query, and late writes invalidate one key's projection. Delete scans rows; not a
durable/persistent DB or concurrent engine. These are design/contract tests, not
unstructured statement-extraction tests; ambiguous effective time requires caller
metadata or an explicit abstention.

Domain-specific truth/conflict semantics belong in declarative schema, not core:
single-valued (one residence or status at a time), set-valued (multiple allergies,
skills), scoped temporal facts, explicit corrections/retractions. Keep original
assertions and provenance available. Query-aware decay may rank *inactive* values
lower when current-state intent is explicit; never decay away historical evidence.
Prior global decay regressed LoCoMo; no new global decay default.

## 4. Locale date grammar

67 small authored expression tests: ISO dates, one localized month form for May,
unambiguous past/future relative expressions, numeric ambiguity, impossible dates,
multiple dates, and ambiguous Hindi/Odia/Hinglish relative words. Explicit locale and
fixed UTC clock; Gregorian calendar, whole expression only. Native day-level parse
35/67 (4/36 positive expressions); prototype 67/67 (36/36 positives, 31/31
abstentions). Native no match counts as abstention. This is a deliberately narrow
locale grammar, not a free-text temporal parser or proof of all months/calendars.
Unconfigured formats abstain. Separate locale-specific annotation tests, ambiguous
date policy, timezone/DST and locale inference must be developed before integration.

## 5. Proposed implementation boundary

- Core retains verbatim storage, tenant/session isolation, hard budget, source IDs,
  baseline rankers and deterministic behavior.
- Pluggable versioned LanguageProfile: normalization, language-aware tokenization,
  aliases, date/number/unit grammars; optional local multilingual encoder behind
  existing Embedder contract. No automatic translation or generative core call.
- DomainProfile: trusted schema vocabulary, aliases, relation types, entity keys,
  field cardinality and temporal semantics. Integrator-provided structured observations
  isolated from untrusted text extraction; confidence/provenance explicit.
- Candidate rank hook: bounded graph/alias expansion with scope checks, deduplication,
  support trace, abstention on ambiguity; keep native fallback.
- Budget policy: after exact-count validation and robust paired eval, optionally
  use minimum context when trustworthy evidence is complete; never infer completeness
  from one high score. Rendering memoization is independent output-preserving change.
- Evaluation: real domain and cross-lingual datasets (held out by entities/templates,
  not merely case IDs), multilingual encoder comparison, no-match and negation controls,
  raw/typed-source conflict handling, full native suite, concurrency, erasure,
  latency/RSS/write costs, actual token accounting, and paid QA only after permission.
  Profile calibration must not tune on final test set. All paid calls stay outside core.

## Reproduction

From repository root, install Model2Vec/numpy dependencies and use the local verified
Potion model directory. Set TZ=UTC, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1,
TOKENIZERS_PARALLELISM=false, PYTHONPATH=. . Use same versions as PR #100 manifest.

- python research/2026-12-31-portable-memory/probe.py --model MODEL_DIR --out profile-results.json --workers 6
- python research/2026-12-31-portable-memory/analyze_profiles.py --input profile-results.json --out profile-summary.json
- python research/2026-12-31-portable-memory/chain_probe.py --model MODEL_DIR --out chain-results.json
- python research/2026-12-31-portable-memory/events.py --out event-results.json
- python research/2026-12-31-portable-memory/locale_dates.py --out locale-date-results.json
- python research/2026-12-31-portable-memory/failure_taxonomy.py --rows research/2026-12-31-retrieval-matrix/locomo_rows.jsonl.gz --out failure-taxonomy.json

Compressed files contain metrics and authored synthetic result labels, not real user
data. To unpack use gzip -dc; the analyze script can read compressed results directly.
Raw source benchmark datasets/models are intentionally excluded. Nothing shipped,
no production code defaults changed, no real domain-specific or multilingual dataset
run, no exact provider tokenizer, no new generative/paid call, no full native suite.
