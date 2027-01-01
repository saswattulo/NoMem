# Financial table evidence: private execution handoff

**Status: completed offline. Promotion gate failed.** See [report](REPORT.md), [development](results-dev.json), [test](results-test.json) and [freeze](freeze.json). Follow-up to PR #102 (domain transfer), #103 (judged multi-hop), #104 (render cache), #105 (fit-aware packing). No production changes or paid calls. Base runtime: e084817b0b43c5903451e8b5cf1ad8fd97deef57 (v0.10.0).

PR #102 tested 21 held-out FinanceBench questions, but only 4 were exact-mapped. Potion retrieved all four required candidates and packed complete evidence for one; page recall was 27.5%. A coarse page hit cannot show whether a numeric row, period, header or unit was present. PR #105's novel packing order missed its gate and added latency. Do not rerun LoCoMo, LongMemEval, ContractNLI, domain vocabulary or embedding sweeps. This experiment isolates financial document representation and common source evidence.

## Frozen research questions

1. Can visual PDF adjudication increase trustworthy, complete source-word mappings beyond the original 4/21 held-out exact questions?
2. Does preserving table rows and nearby verbatim header/unit lines improve packed complete evidence at the same 4K budget?
3. Is the gain caused by improved candidate evidence or reduced packing loss?

This is a table-aware segmentation experiment using **existing verified Poppler layout text**, with PDF visual review for alignment. It does not claim a general-purpose PDF table extraction, OCR, correct numerical calculations, or official FinanceBench QA. If PDF-native text or geometry differs materially from pinned layout text and evidence cannot be aligned safely, mark unresolved (record reason); do not silently repair source coordinates. A later independent PDF geometry/OCR extraction experiment is warranted if alignment coverage remains low.

### Arms (one comparison only)

- **B fixed:** exactly PR #102's 220 whitespace-delimited source-word chunks, each page independently. Assert original message IDs/text against private normalized mappings, and original automatic gold block IDs.
- **T table-aware:** deterministic layout row detector. At least two consecutive (or separated by one blank line) label+two numeric-cell rows, column starts within six characters, same number of numeric columns. Preserve raw values, labels and separators; three rows or 120 body words per normal block. Copy up to two nearby raw header-like lines (years/units), with source ranges; retain all prose in 220-word blocks. Oversized rows fall back to original-size chunks. No semantic label/value pairing, invented units, answer extraction, question-dependent ingestion, query expansion or additional searches. All source words are covered; repeated headers cannot yield duplicate source evidence credit. Native NoMem rank packing, no #104 or #105 hooks.

Both use all 26 verified PDFs' canonical layout text, identical original 25 development and 21 held-out questions, original company split, independent document corpus/tenant. Potion base 8M, same model files and package versions as PR #102, local o200k_base counter, 4,000 counted tokens and K200/P200, auto archival, rank packing, guard on, strict budget, no facts or annotation/conflicts, dates verbatim, empty active session. Exact counter counts NoMem's rendered text plus estimated chat framing, not provider invoice tokens. Check isolation and full returned-message recount on each scored query. Sequential CPU-only; alternate arm order by document, no production SLA.

### Evidence adjudication before retrieval

Every source PDF/text pair, source metadata and normalized finance mapping must match PR #102 SHA256. No downloads required. First pass uses source-word offsets on the canonical page to reproduce exact (unique NFKC/casefold/whitespace-insensitive) snippet alignment. Original exact-mapped gold block IDs must match. It exports **private** review tasks for remaining items, including the originally excluded question. Every task needs a disposition.

For each missing item, inspect the actual page of the verified PDF (zero-based metadata index, viewer page = index+1) and corresponding canonical text, along with the annotated snippet. Match the **entire evidence item**, including relevant row labels, period/header and unit when needed for interpretation—not merely the answer value, same page or similar wording. Allow multiple disjoint source-word intervals if table row and header are separated or serialized in another order. Never correct a wrong page based on a retrieval hit; never infer missing numeric sign, period, unit, entity, or cross-page data. If ambiguous/duplicated, mismatched, missing, scanned, unsupported source, or no reliable canonical alignment, set unresolved. Labeling may inspect annotations and PDF sources but **not retrieval scores or packed output of either arm**; do not use answers to find/invent gold. Avoid LLM calls; inspect locally. A second independent reviewer should confirm manually verified positives if available; otherwise disclose single-reviewer labels and treat gain as exploratory.

Produce a private JSONL review record per task (example IDs/offsets invented):

```json
{"qid":"12","evidence_index":0,"status":"verified","ranges":[[5,42,47],[5,66,69]],"note":"Visually aligned full row and applicable header to canonical words."}
{"qid":"15","evidence_index":1,"status":"unresolved","ranges":[],"note":"Annotated column association not recoverable from canonical layout."}
```

Ranges are zero-based page, start word inclusive, end word exclusive. Sorted non-overlapping on annotated page; exact ranges, not entire page. A question contributes to source metrics only if **every** required item is aligned. Missing items count in mapping census, never negative questions. Coarse page metric separate: whole question's pages must be verified, using original 90% full-page distinct-word check or verified manual alignment. Unresolved unsupported queries enumerated in census, never quietly dropped. Review helper writes private source line/word numbers. Keep PDFs, extracts, raw annotations, tasks, review notes, questions, answers, prompts, row-level results and frozen source files with raw text in private storage, not GitHub. Publish aggregate numeric results and hashes only (FinanceBench subset terms as documented in #102).

Freeze all reviews, code/config SHA and hashes for **both** representations before inspecting any retrieval outcomes. Development is a diagnostic of frozen policy only, not a tuning sweep. If implementation or label protocol must change after observing dev, create a different version and freeze changes before viewing held-out outcomes; do not reselect a winner on test. Run test once with unchanged code. If preflight fails (including automatic mapping discrepancy), document/stop until resolved without held-out retrieval tuning.

### Metrics and gates

Primary metrics on same canonical source-word intervals for both arms: fraction of required evidence items completely covered, macro source-word recall, all-required-evidence question coverage; candidate vs packed; original exact subset vs newly adjudicated subset separately. A partial item is never complete, a label from one row cannot count as another, repeated headers count once. Coarse page recall secondary only. Also report cohort mapping census/counts, all evidence complete questions, full-candidate-but-incomplete-packed questions, company count, mean counted tokens, block counts, ingest timing, search and native context p50/p95, candidate and packed counts, observed budget/isolation violations and API expenditure. No answer accuracy claims. Paired 5,000 company-cluster bootstrap draws (small groups; descriptive intervals). One explicit search for candidate audit plus independent native build with its own search per measured query; not multi-hop deployment.

Predeclared promotion gate: >=12/21 held-out questions with full source items across >=6 companies; packed item recall improvement >=5 pp with positive lower 95% company-cluster interval; complete evidence fraction not lower; no counted budget or isolation violations; p95 build ratio <=1.25, no missing source words. Even if passed, require independent mapping review and larger fresh filing cohort before production or paid reader. If not passed, no default change and no paid QA; classify limitation (extractability, retrieval, packing, source size, latency). Record negative outcomes. Do not claim successful general PDF extraction if layout-only representation helps.

## Execute from the existing private coding workspace

No production files. Confirm connected Git author is Saswat Tulo. Check out this research PR in a fresh worktree using pinned base runtime. Do not merge or change defaults. Original PR102 package versions (pinned_artifacts.json), verified local model/cache. If missing, report, do not silently switch tokenizer/model. Keep verified originals read-only. Work offline; no API keys/payments needed. Choose unused private output directory outside Git and original artifacts.

```bash
export D=/workspace/pr102-private/dt
export POTION=/workspace/pr102-private/potion
export TIKTOKEN_CACHE_DIR=/workspace/pr102-private/data-gym-cache
export PYTHONPATH=. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
umask 077
R=research/2027-01-01-financial-table-evidence
PRIVATE=/workspace/pr102-private/financial-table-study
mkdir -p "$PRIVATE"
python -m unittest discover -s "$R" -p 'test_*.py' -v
python "$R/prepare.py" --root "$D" --out "$PRIVATE/tasks"
# Complete every row in tasks/review_tasks.jsonl in a private reviews.jsonl.
# Inspect PDF and canonical source using:
# python "$R/review_page.py" --root "$D" --doc DOCUMENT_NAME --page ZERO_BASED_PAGE --out "$PRIVATE/page-words.txt"
# Choose nonexisting page output paths. Never export raw reviews to GitHub.
python "$R/prepare.py" --root "$D" --out "$PRIVATE/frozen" --reviews "$PRIVATE/reviews.jsonl"
# Freeze review and input manifest hashes before inspecting retrieval.
python "$R/evaluate.py" --frozen "$PRIVATE/frozen" --split dev --model "$POTION" --out "$PRIVATE/dev-results"
python "$R/evaluate.py" --frozen "$PRIVATE/frozen" --split test --model "$POTION" --out "$PRIVATE/test-results"
```

Publish REPORT.md, aggregate results-dev.json and results-test.json, reproduction environment, preflight hash verification, code/label freeze revision, coverage/exclusion reasons without source snippets/identifiers, tests and outcome against gate to this PR. **Do not commit private rows or review records**; aggregate JSON contains only metrics, counts and hashes. No need to reproduce previous benchmark scores: B arm is essential only to compare new source-range evaluation and table-aware representation under equal conditions. Report exact tokenizer package versions and whether original cache reused. Include aggregate block-count/ingestion metrics derived from private rows and source census, not question-level rows.

## Local fixture validation

Nine unit/integration tests passed here (Python 3.12, ScriptCounter/rules for tiny constructed end-to-end probe): table group/header segmentation, signed/missing values, prose handling, two tables, full word coverage, unique exact matches, no false same-page or duplicate-word credit, manual interval validation, and native two-arm scope/counted budget checks. The initial fixture stage used no real data. See REPORT.md for the subsequent private execution. Fixture is not an accuracy benchmark. Candidate detector is heuristic, misses some unruled or single-row tables, does not assign column labels to values and cannot recover OCR-only pages. It preserves all raw source words, but may over-detect prose and copy redundant headers. These are limitations to measure, not claims of correctness.
