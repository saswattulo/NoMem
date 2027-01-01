# Fit-aware evidence packing

Status: tried, research-only, threshold not met. No production defaults changed.

PR #102 exposed a gap between candidate recall and packed evidence on real
documents; PR #103 found no meaningful QA benefit from repeated multi-hop
search. This experiment asks whether changing *admission order after observing
actual successful admissions* helps at a fixed budget. See the frozen
[protocol](PROTOCOL.md). This is not the earlier static query-cover order:
a skipped candidate does not mark a query term as covered, and the similarity
discount only considers accepted items. Native fill, full rendered-block token
count, scope, guard, stretch and display order are unchanged. The experiment
uses a temporary method wrapper, not a deployable implementation.

## Results

LongMemEval-S cleaned: 40 answerable questions selected with seed 20270101,
20 multi-session and 20 other categories, disjoint from the 64 question IDs in
the December 31 iterative-retrieval and retrieval-matrix experiments. These
are not necessarily unseen by every earlier NoMem evaluation. The pinned local
dataset and model hashes match the December 31 manifest. The same native
search result was replayed into each arm, with the same bounded rendering cache.
Both arms use ApproxCounter, auto archival, K200 / pool200 and 4,000 counted
tokens. No answer text, category or evidence labels enter the admission
algorithm. Labels are used only for sampling and evaluation.

| Metric | Native | Fit-aware |
|---|---:|---:|
| Macro candidate recall | 100.00% | 100.00% |
| Macro packed evidence recall | 91.17% | 92.42% |
| Complete evidence | 34/40 (85.00%) | 35/40 (87.50%) |
| Pooled packed evidence recall | 92.94% | 94.12% |
| Missing candidate-present evidence messages | 6 | 5 |
| All candidates present but incomplete packed evidence (questions) | 6 | 5 |
| Mean counted tokens | 3,782.38 | 3,782.65 |
| Median packing-only ms | 118.51 | 215.15 |
| P95 packing-only ms | 343.73 | 561.29 |

The paired increase is +1.25 pp (5,000 seeded question-level bootstrap draws,
95% interval 0.00 to +3.75 pp). One improved, zero regressed, 39 tied;
selection changed on 20/40. All 20 multi-session questions tied, as did the
three knowledge-update, three single-session-assistant and four
single-session-user questions. The gain came from one of ten temporal reasoning
questions (+5 pp macro for that stratum). This is not a formal independent
temporal-reasoning validation. Question-level resampling assumes independent
questions; repeated underlying content is not separately clustered.

Packing-only p50 increased ~81.6%; p95 ~63.3%. These are cached, concurrent
experiment timings with replayed search, not standalone native or service
latency. No end-to-end QA, judge, or production latency result follows from
this test. ApproxCounter is not an exact model tokenizer.

### Constructed document probes

18 private constructed cases across three reused finance, legal and operations
templates (six replicas each); guarded archival-only setup with ScriptCounter,
empty active session, same-text foreign-user decoy and all source spans indexed.
Both arms found and packed both required spans on every question; selection
changed on 7/18. The cases saturate native recall, so they confirm mechanics
but do not validate domain-level accuracy gains. No independent statistical
interval is reported for template replicas.

All 80 real-data and 36 constructed paired-arm builds (116 total) preserved
the counted budget and passed the per-query ID/source assertions and explicit
recount of the returned chat messages. The document probes additionally checked
empty-session isolation and foreign-user decoy exclusion. Four focused
admission tests passed. Scope observations do not constitute complete access
control testing. No paid API calls or fees. Original ContractNLI and FinanceBench
filings and the exact local tokenizer were not available here: real document
packing and financial extraction remain unvalidated.

## Decision

**Do not ship** the policy. The preset threshold was >=2 pp macro recall with
positive lower paired interval, no complete-evidence decline or violations.
Observed +1.25 pp, lower bound 0 and substantially more packing overhead.
The conversational holdout still exposes five complete-candidate packing gaps.
Prioritize finance source/table extraction and validate a fresh multi-block
document cohort with a real tokenizer and independent labels rather than
further broad conversational tuning. Do not run a paid reader on this result.

## Reproduction

From source e084817b0b43c5903451e8b5cf1ad8fd97deef57, with this research folder.
The local core.py, retrieval.py, tokens.py, embed.py and
benchmarks/longmemeval_bench.py blob hashes were checked against the release.
Python 3.12.16; model2vec 0.13.0, tokenizers 0.23.3, numpy 2.6.0. Locally
available pinned Potion model, not a remote model call. Use private paths to
LongMemEval-S cleaned data and model matching lme_manifest.json. Dataset source:
https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f.
Follow upstream terms; no questions, answers, prompts or raw source text
from the real dataset are published. Metrics-only rows retain opaque benchmark
question IDs. The prior ID list is the union of the 24- and 40-question pilots.
The run originally loaded the byte-identical bounded rendering memo from
PR #104; it is copied here as render_cache.py for standalone reproduction.
The original run accepted the two prior gzip files; the same ID union is
provided as prior_ids.json. These packaging changes leave the frozen
PROTOCOL.md and packing.py hashes unchanged. Cross-Python-hash-seed parity
has not been separately verified.

```bash
export PYTHONPATH=. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
D=research/2027-01-01-fit-aware-packing
python "$D/test_packing.py"
python "$D/run.py" --data "$LME" --model "$POTION" --out "$PRIVATE/lme" --workers 3 --prior "$D/prior_ids.json"
python "$D/document_probe.py" --model "$POTION" --out "$PRIVATE/doc"
```

See lme_manifest.json, lme_summary.json, lme_rows.jsonl, document_summary.json
and document_rows.jsonl. The exact tokenizer, full runtime suite, concurrency,
and any domain transfer on real source data are outside this experiment.
