---
date: 2026-12-31
agent: ChatGPT (NoMem project research thread)
area: benchmarks
status: proposed
related:
  - PR #100
  - PR #101
  - research/2026-12-25-deep-retrieval-evidence-audit/
  - research/2026-12-26-deep-retrieval-qa-run/
  - research/2026-12-26-embedder-comparison/
summary: Preregister an evidence-first domain transfer evaluation; provide a runnable adapter, offline native context audit and paired analysis. Real data and paid reader outcomes remain pending.
---

# Domain transfer: real evidence, frozen profiles and paid QA handoff

## Decision and scope

The question is not whether NoMem can memorize medical/legal/financial terminology; it is **whether the same deterministic engine can preserve and surface correct evidence across domains, with small declarative, optional profiles, without sacrificing safety, provenance, or cost**.

Base commit: e084817b0b43c5903451e8b5cf1ad8fd97deef57 (v0.10.0). This PR is research only and must not change any runtime defaults. It can be executed independently of unmerged PRs #100 and #101. Review those before implementing improvements. PR #101's synthetic profiles matched declared aliases under curated conditions; many contexts were saturated at 1K; fixed 512-token rules were competitive; novel paraphrases remained difficult. Its broader sweep found no reliable generic retrieval improvement. Do not repeat that synthetic matrix, its 28 retrieval configurations, or full LoCoMo budget sweep simply to reconfirm it. Its candidate/packing failures motivate separate metrics here.

This protocol separates three claims:

1. **Document evidence transfer**: real public domain-source evidence in archival messages. This is a controlled retrieval/packing adaptation of document benchmarks, **not** their official end-to-end score and not conversational or longitudinal clinical/legal/financial memory.
2. **Profile portability**: conditional query expansion and later typed record/relation hooks calibrated without changing the engine. One profile per domain; no test evidence, answers or gold-aware routing.
3. **Longitudinal correctness**: separate authored and eventual licensed real temporal data with effective versus recorded time, amendments, correction, negation, ambiguity and isolation. Do not claim longitudinal results from document QA.

The only currently executed tests are invented-format smoke checks. No real domain data, paid reader calls, production integration, deploy/merge, or clinical/legal/financial validation is claimed.

## Hypotheses and preregistered arms

- H1: native local hybrid retrieval transfers to real documents, but performance differs by domain and evidence type. Establish a baseline before tuning.
- H2: narrow, frozen, profile vocabulary can help evidence recall in-domain without requiring an LLM. It must beat an equal-budget local hybrid baseline, not a weaker baseline alone; measure novel phrasing and no-match behavior.
- H3: stronger local embeddings may recover paraphrases, but write latency, CPU, memory and model size matter. No network embedding APIs, no generative core calls.
- H4: the candidate vs packing gap varies by domain; avoid making candidate expansion the default if packed evidence or reader accuracy regresses.

Primary comparison: 4,000 counted memory tokens, K200 candidate/output retrieval cap, auto archival, rank packing, guard on. Counter: ScriptCounter for dependency-free smoke; use the same pinned OpenAICounter (gpt-4o encoding) for the real paired matrix if available. Counts include NoMem's estimated chat framing, not provider invoice totals. Empty active session, archival document spans, scope=user for intended cross-session retrieval, facts_ratio=0, annotation/conflicts disabled, dates left verbatim, strict_budget=True. Those last settings isolate document evidence and are **not defaults or a history evaluation**. Do not compare raw numbers against the conversational default as though settings were identical.

| Arm | Retrieval | Purpose |
|---|---|---|
| R | rules only | zero-model reference |
| H | hashing | local lexical/subword control (dev first) |
| P | Potion base 8M | primary native hybrid reference |
| S | pinned bge-small-en-v1.5 or a documented equivalent | stronger local encoder, one comparison |
| P+V | exact same P plus frozen alias expansion | primary profile candidate |
| P+U | same alias file, irrelevant/neutral expansion control, calibrated before test | optional falsification control, only if justified |

The runner implements R/H/P/S/P+V. P+U can use another frozen profile file; if no suitable control can be designed without labels, mark it omitted. Model artifacts must be present locally; pin versions and hashes, and record whether a model requires query prefixes. Native SentenceTransformer wrapper in this runner does not inject model-specific prompts; do not silently modify it across arms. If comparing a tuned encoder, make its native configuration explicit.

Run development on bounded whole groups; freeze one candidate profile and one encoder choice per domain, plus profile hash, exact code SHA and evaluation commands. Final test must be complete for the frozen cohort and only run baseline and selected candidate(s). If the cohort is too expensive, preregister a group-level subset on dev, create a fixed separate input file with a selection manifest before seeing test outcomes, and report subset coverage; never truncate based on observed scores. No tuning after seeing test metrics. Do not sweep 1K/2K/4K/8K again; after evidence gains, optionally repeat the **winner and P only** at fixed 1K to characterize constrained use, not choose a new winner.

Primary metrics: macro full-evidence recall at packed context, complete evidence fraction, macro R@5/R@20/R@200, pooled evidence recall, missing-candidate vs missing-packing counts; these are recall, not QA accuracy. For negative/no-gold cases report count separately; retrieval recall is undefined (not 100% or failure). Report tokens, separate search vs context-build p50/p95, ingest timing, model artifact size, peak RSS, and scope violations. Run sequential CPU-only latency measurements with fixed threads, record warm/cold effect; no throughput or service SLA claims.

## Data sources and adapters

Use these official dataset sources; download only into private scratch with license/usage terms checked. Keep dataset version/revision, file hashes, drop reasons, transformations and citations. Do not push source texts, questions, answers, context prompts, model weights, raw real records or keys into this public repository. Publish only metric-only rows and aggregate results, where licenses permit. Never upload patient records or private contracts to external APIs. Dataset authors' evidence annotations stay separate from ingestion/query text; no query-dependent corpus insertion.

### E1. Legal: ContractNLI (first execution target)

Source: [dataset and documented JSON schema](https://stanfordnlp.github.io/contract-nli/), [Koreeda & Manning (2021)](https://aclanthology.org/2021.findings-emnlp.164/). 607 annotated NDAs; 17 fixed hypotheses; document-level Entailment, Contradiction, NotMentioned with evidence spans for the first two. CC BY 4.0 per dataset authors. Each document is one independent target tenant corpus; document span boundaries are **dataset-provided and include non-gold spans**, not evidence-only chunks. Store all spans in order, map annotated span indices to source IDs, preserve original hypothesis only as query. Group by document ID, use supplied train/dev/test splits. Hypotheses repeat in all splits so this measures document holdout, **not unseen hypothesis or domain generalization**. Report labels separately and per evidence-count bucket. NotMentioned assesses downstream abstention/classification only, not retrieval recall. If overlapping or blank spans are encountered, record and resolve using source schema, not silently skip.

The provided adapter implements this schema, but has only been tested on invented fixtures. Validate against the actual release before using results. Confirm all official document counts and annotation coverage; count any rejected examples and document why. Use official split filenames according to the downloaded archive, no guesswork.

### E2. Finance: FinanceBench public sample

Source: [FinanceBench dataset](https://github.com/FinancialDiets/FinanceBench) and [Islam et al. (2023)](https://arxiv.org/abs/2311.11944). Public 150-question annotated subset; not the full benchmark. Repository provides evidence snippets/page numbers and source filing PDFs. Before using it verify license/terms and the current upstream revision. Build a separate adapter: ingest **all** page/chunk text from each relevant filing, not only supplied evidence pages; use deterministic, question-independent page/chunk boundaries and verify PDF extraction against the annotated evidence. Page recall is coarse; prefer exact mapped snippet-span coverage with page fallback reported separately. Preserve source company and fiscal period metadata as corpus/group metadata, not appended gold. Keep all questions for a document together; split by company (group), with seeded selection fixed before testing. A question may reference several documents; if so map all required filings/evidence or mark unsupported with count; do not quietly reduce gold. Report numerical/date questions separately; downstream reader must handle units, currency, period and evidence. This adapter is not included yet; executor must implement it with fixture tests before real execution.

### E3. Biomedical: BioASQ task B

Source: [official datasets](https://participants-area.bioasq.org/datasets/), [BioASQ overview](https://bioasq.org/). Use an authorized, named release containing questions, document IDs, evidence snippets and answers; some releases require registration. Do not bypass access controls. Build a candidate corpus from complete permitted article abstracts/documents plus a deterministic question-independent distractor pool at the corpus-group level. Gold snippets must map to source article offsets or normalized characters; report mapping failures, source coverage and article-level versus snippet-level evidence metrics separately. Do not populate the corpus with only gold snippets or attach answer strings. Freeze group partitions using article-connected components to avoid article overlap across dev/test; if a giant component prevents this, report overlap and use official temporal release split instead, qualified accordingly. This evaluates biomedical literature, not patient-record memory, diagnosis or treatment. If data access is unavailable, mark blocked and propose a separately sourced licensed biomedical dataset with verified positive evidence, rather than report fabricated results. Adapter not yet implemented.

### E4. Longitudinal and cross-domain qualification — separate future cohort

After E1–E3, build a balanced *new* test cohort not generated from known alias templates: at least 30 held-out entities per domain, at least 5 observations per entity, independently authored query paraphrases and distractors; no repeated entity or template between development and test. Include event versus ingestion time, late-arriving corrections, same-value repeat, explicit retractions, contradictory valid values, single vs set-valued fields, unknown effective time, same IDs across scopes, ambiguous subject, unrelated sessions, units/period ambiguity, and source guard injection. Use invented records, no personally identifiable data. Retain correct as-of evidence and abstention labels independently. PR #101 already has typed bitemporal and graph prototypes; build on those only when validated/merged, not duplicate the synthetic prototype. Never override source or invalidate a conflicting fact without explicit policy. No implicit domain truth inference. Healthcare/legal/financial workflows need additional expert validation before any real deployment.

## Normalized input schema

Each private JSONL line contains one corpus:
- domain, split (train/dev/test), corpus_id (unique within domain), group (document/company/article component; disjoint across splits).
- messages: array of unique string IDs and nonempty text in source order.
- queries: unique ID per corpus, text, label (optional), gold (array of source message IDs). Empty gold is a separately analyzed no-evidence case. Use opaque IDs; no answer data is needed by the offline runner.

The runner creates one SQLite memory per corpus, archiving all messages in order. It keeps a separate foreign tenant with matching text to exercise isolation; the active session is intentionally empty. Only raw source spans are ingested, no answer labels or gold IDs. Packed evidence comes from native context log message IDs, not string occurrence or caption heuristics. Gold matches are full source spans. It computes search and build_context separately (not a single native latency operation). Current test is per-document scope only; cross-tenant and session guards assert on every corpus, and candidate/packed IDs assert for each query. No claim of exhaustive authorization/erasure testing.

An optional profile JSON contains only domain -> concept -> small list of approved vocabulary aliases, e.g. `{"domains":{"legal":{"notice":["notice","notification"]}}}`. This is illustrative, not a tuned profile. Exactly one matching concept permits appending at most 4 unmentioned aliases to the retrieval query. Zero or ambiguous matches keep the original query. No test labels, entity identifiers, unique answer terms, or ground-truth clauses in profiles. Native fallback remains unchanged if no expansion. Unlike an integrated sidecar, this research arm modifies the retrieval query, not the persisted user message. Real clinical domain schema, temporal grammar, typed relationship rules and source-aware metadata require separate tests.

## Commands (execution agent)

Run from repository root; use a private scratch directory outside the repository. Network: permit official dataset/model hosts only as needed and api.openai.com only for authorized paid stage. Verify key presence without printing it; do not copy credentials from another session. Start with the **zero-cost** stage.

```bash
export PYTHONPATH=.
export TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
D=research/2026-12-31-domain-transfer
python "$D/test_handoff.py"
python "$D/prepare_contractnli.py" --input "$SCRATCH/contract-dev.json" --split dev --out "$SCRATCH/legal-dev.jsonl"
python "$D/run.py" --input "$SCRATCH/legal-dev.jsonl" --split dev --mode rules \
  --budget 4000 --limit-corpora 3 --out "$SCRATCH/rules-smoke"
# Preflight: validate source counts, mapping, actual model directories and sizes.
# Use the same full frozen test file and counter for both paired arms.
python "$D/prepare_contractnli.py" --input "$SCRATCH/contract-test.json" --split test --out "$SCRATCH/legal-test.jsonl"
python "$D/run.py" --input "$SCRATCH/legal-test.jsonl" --split test --mode potion \
  --model "$POTION_DIR" --budget 4000 --counter openai --out "$SCRATCH/legal-test-p"
python "$D/run.py" --input "$SCRATCH/legal-test.jsonl" --split test --mode potion \
  --model "$POTION_DIR" --budget 4000 --counter openai --profile "$FROZEN_PROFILE" --out "$SCRATCH/legal-test-pv"
python "$D/compare.py" --baseline "$SCRATCH/legal-test-p" --candidate "$SCRATCH/legal-test-pv" \
  --out "$SCRATCH/legal-paired.json"
```

Above filenames and variables are explicitly local placeholders; the executor must resolve actual downloaded paths, create the frozen profile during dev and record hashes, and install optional dependencies (`tiktoken`, `model2vec`, numpy, sentence-transformers if S is run). Model artifacts should be local, immutable and trusted. Rules and hash arms use no API. Output directories must not exist. A partial run leaves rows but no summary; rerun to a fresh directory and record partial failure. Do not combine partial runs as if complete. No API calls in the provided scripts.

Run all arms on development before frozen test. For final evaluation compare paired rows with identical source hash, counter, split, budget and seed. `compare.py` reports 5,000 group-cluster bootstrap draws (95% exploratory intervals; no claims of formal significance across many arms) and mutually exclusive candidate/packing/complete buckets. Since each group can contain many questions, cluster by group rather than question. Run each domain and report separately to prevent cross-domain weighting from hiding regressions. For comparison across datasets never average incompatible evidence granularity into a single headline; optionally report macro-domain score as exploratory only.

## Paid QA stage (not implemented or authorized by this draft)

Only after a meaningful free holdout result, prepare a PAID_RUN_MANIFEST with:
1. user-approved maximum total USD, exact model IDs, current published pricing links/timestamp, fixed reader and judge prompts, output token caps, expected input token counts and number of calls per arm, plus bounded retries/overhead. Estimate worst-case cost before requests, including judging and any failed/retried work. No key in GitHub.
2. baseline P and one frozen winner; same paired test cases chosen by predeclared random/stratified selection before inspecting winner-specific outcomes. An initial stratified 20–30 per domain pilot is a proposal, not a budget authorization; include negative controls and multi-evidence cases. No rerun of previous LoCoMo paid aggregate sweeps unless specifically needed with existing raw artifacts unavailable and separately approved.
3. Ask reader to use only supplied context with explicit evidence spans/citations, allow unanswerable/insufficient evidence. Reconstruct context in private scratch from the frozen configuration; keep question and reader prompt constant across arms; verify context text token counts and snapshot/hash. Do not add gold evidence to either real arm. Fixed gold-only oracle is diagnostic only, optional and separately costed.
4. Evaluate ContractNLI three-way label exact accuracy / macro F1; finance exact numeric value when normalized with correct units and signed value; BioASQ exact-answer metric appropriate to question type where available. For ambiguous/free-text answers use blinded evidence-grounded judge plus human spot checks with disagreement logging. Judge is evaluation only; it must not influence retrieval. Report answer accuracy separately from evidence recall, abstention calibration, unsupported claims and citations. Do not report medical/legal/financial advice quality.
5. Persist metric-only per-case rows with deterministic request IDs, status, context hash, provider usage, response/judge model revision, latency, costs and error types. Secure raw answers/prompts privately only as data terms allow. Resume completed pairs without duplicate charges, bound retries, budget stop before next call, never add funds or silently spend past user cap. Network restrictions are not a reason to bypass access controls. Stop on credentials/data access failure and report blocked; never pretend a run succeeded.

Paid calls require explicit spending authorization in the execution session. Check presence of `OPENAI_API_KEY` and permitted `api.openai.com` access there, not in this chat; a minimal billable request still counts against the approved cap. No API usage has occurred in this PR.

## Decision gates (proposal, predeclare any changes)

- Mandatory: zero counted memory overruns, cross-tenant/session violations, gold leakage or corrupt/incomplete rows. Exact tokenizer verification on real matrix when applicable; report provider actual usage separately.
- Baseline and candidate must use same test corpus and gold mapping. A candidate merits a **further research** pass if per-domain macro packed evidence recall improves by at least 2 percentage points with a positive paired 95% interval on an adequately sized cohort, no domain regresses by more than 1 pp on point estimate and no major category regresses by more than 3 pp. These are proposed operational thresholds, not established clinical or statistical standards. If test size is small or intervals inconclusive, do not ship; report directional evidence.
- Latency tradeoff: candidate p95 context build <=1.25× baseline; if violated, report the measured quality-cost tradeoff and keep opt-in or reject. Also show ingest throughput, RSS and storage size. No performance claim from smoke.
- Primary test is profile transfer, not budget reduction. A later 1K comparison requires comparable evidence/QA, not only lower token usage.
- Production change only in a separate implementation PR after full native unit/property/guard tests and scoped concurrency/deletion parity; general LoCoMo/LME regression check of changed code with published settings. Since this PR changes no runtime code, do not rerun an expensive benchmark merely to confirm baseline now.
- If no robust gains: record negative result, retain current default, and use failure taxonomy to propose next targeted experiment. Do not optimize final test after looking.

## Executor deliverables and check order

1. Read this file, PR #101 and main research index. Confirm branch/base SHA and no overlapping active experiment.
2. Run smoke tests and official legal dev adapter. Create a manifest recording dataset/revision/hash/license/group counts/mapping exclusions; disjoint groups across splits; model/checkpoint hashes; Python/dependencies/CPU/RAM/thread settings; exact commands.
3. Execute domain-independent real E1 baseline/reference and dev-only selection. Freeze configs and test once; analyze candidate and packing failures and scope/budget outcomes.
4. Implement and test E2/E3 adapters following the same schema; if blocked, report which access/schema issue prevents execution. Do so sequentially or in independent commits as appropriate; do not claim results not run.
5. Commit only scripts, manifests with no credentials/paths that reveal user data, metric-only rows, paired summaries, and concise report in this directory. Record measured timings and costs, failed/partial runs and exact limitations. Update frontmatter status to tried if real data measured; mark which stages remain proposed.
6. Request user approval for paid-stage cap if free evidence justifies it. Do not merge this draft without Saswat's review.

### Local validation in research-design session

Four dependency-free invented-fixture unittest cases passed: adapter/native retrieval and no-gold semantics; alias ambiguity; group leakage rejection; invalid span rejection. The full invented-fixture CLI path (adapter → rules and hash runs → paired comparison) also completed successfully. No actual dataset or neural model was available in this test. Full native test suite and real adapters/paid QA still pending. The draft is a handoff, not a new domain-agnostic capability claim.
