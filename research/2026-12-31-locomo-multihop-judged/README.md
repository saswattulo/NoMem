---
date: 2026-12-31
author: Saswat Tulo
area: benchmarks
status: proposed
related:
  - PR #100
  - PR #101
  - research/2026-12-26-deep-retrieval-qa-run/
  - research/2026-12-31-iterative-retrieval/
summary: Paired category-1 LoCoMo reader/judge test of native retrieval versus bounded three-hop expansion, matching the previous paid scoring protocol.
---

# Multi-hop LoCoMo: paired judged answer accuracy

## Research question

Does the previously tested bounded iterative retrieval actually improve **answer accuracy** on genuine LoCoMo multi-hop questions, even though prior evidence-recall results did not support enabling it by default?

Previous paid `deep_retrieval()` run (2026-12-26): J 77.92 overall, F1 56.22, **multi-hop J 61.35**. It used gpt-4o-mini for both reader and judge, temperature 0, the canonical Mem0-compatible prompt strings in `benchmarks/qa_bench.py`, ApproxCounter 4K, K200/pool200, auto archival, Potion, captions, guard disabled. The prior matched 4K iterative experiment (#100) used guard enabled for its free evidence audit; Hybrid3 increased multi-hop R@200 86.80% -> 87.50%, but reduced sampled context recall 78.53% -> 76.03% and increased search calls/latency. #101 later measured multi-hop candidate and packing failures on full audited evidence. Neither research experiment measured J or F1.

**This is a falsification test, not evidence that the expansion improves answers.** Only two arms initially; no new retrieval sweep, no repeat of the full 1,540-question paid benchmark, no tuning on judged outcomes, no production changes.

## Frozen protocol

- Base: NoMem v0.10.0 (main e084817b0b43c5903451e8b5cf1ad8fd97deef57); stack on exact PR #100 head e0e32d80b3af911ee880fc9dbbcbaab244dfb477 to reuse the original unchanged BridgeIndex/IterativeSearch implementation. Do not merge #100 simply to execute this experiment.
- Full canonical category-1 cohort: every question with category 1 and an answer in `qa_bench._questions`, across all 10 conversations. Expect approximately 282; verify actual count against the pinned LoCoMo release before scoring. Do not filter using audit evidence or the prior wrong-answer list. No gold corrections in the primary J/F1 cohort. Original answer string stays unchanged. Optional audit file corrects **only evidence labels for the secondary recall analysis**; report mapping/exclusions independently.
- Baseline: native single pass, unchanged original retriever with the baseline wrapper passthrough.
- Candidate: existing Hybrid3 entity + keyphrase expansion, unchanged heuristic, conditional third hop, at most five native searches. Both follow native context assembly with identical 4,000 ApproxCounter memory tokens, retrieval_top_k=200, pool=200, auto archival, native rank packing, Potion base 8M. Ingest same spoken text, speaker prefix, BLIP captions, timestamps and session IDs through the canonical helper. Exact same question and original gold answer in both arms.
- Match the **paid** LoCoMo harness, including `guard_memories=False`, rather than compare guarded and unguarded contexts. This is an isolated benchmark compatibility setting, not a recommendation to disable guards for real applications. Do not interpret results as the shipped guard-on configuration. Record model artifact SHA256s, dependency versions, source SHA, dataset hash, prompt hashes, UTC timezone, exact commands.
- Reader and judge: `gpt-4o-mini`, canonical `_answer_req` and `_judge_req`, same system/user roles, JSON judge, temperature 0, canonical token F1 and parse_label. This script adds 256 completion-token ceiling and no automatic retries for controllable spending; if a response hits the ceiling, stop and report rather than silently count it wrong. The historical live harness had no explicit output cap. Verify model availability/current prices on execution; record actual returned model IDs. A changed provider/model/prompt is a separate experiment and must not be called a reproduction.
- Primary outcome: paired J (percent CORRECT) and difference; paired conversation-cluster bootstrap (5,000 resamples, 95% exploratory interval, just 10 independent conversations). Report F1, wrong-to-right/right-to-wrong transitions, and matched context evidence recall. Full-message evidence is based on native log IDs, not an answer-word substring test. Audit secondary subset may differ from canonical J cohort; distinguish no-evidence cases.
- Failure taxonomy: missing candidate vs retrieved-but-not-packed vs all evidence present but wrong judge result. Report counts and representative IDs; do not assume complete evidence means a particular reasoning failure. Reader/judge errors and incorrect gold may remain. Report search calls, native context build time (separate from additional diagnostic search), counted memory tokens, actual API usage and cost. Initial calculation is exploratory, no claims of significance from the small conversation count.

## Execution

From repository root, private scratch outside git:

```bash
export PYTHONPATH=. TZ=UTC OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
D=research/2026-12-31-locomo-multihop-judged
python "$D/test_run.py"
python "$D/run.py" contexts --data "$LOCOMO_JSON" --audit "$AUDIT_JSON" \
  --model-dir "$POTION_DIR" --out "$SCRATCH/multihop-contexts"
python "$D/run.py" score --contexts "$SCRATCH/multihop-contexts/contexts.private.jsonl" \
  --provider mock --out "$SCRATCH/multihop-mock"
# Only after approval of the maximum spend and rates, and verification of the key:
python "$D/run.py" score --contexts "$SCRATCH/multihop-contexts/contexts.private.jsonl" \
  --provider openai --max-usd "$APPROVED_USD" --price-in "$INPUT_USD_PER_MILLION" \
  --price-out "$OUTPUT_USD_PER_MILLION" --out "$SCRATCH/multihop-paid"
```

Input paths are placeholders. Omit `--audit` if no verified audit file exists and mark recall as original dataset evidence only. The adapter uses the canonical category filter exactly and fails on missing pairs. The local model is required; do not silently fall back to hashing/rules in the real run. Install dependencies in the execution environment (model2vec, numpy, tiktoken, openai). Verify access without printing API credentials. Use the same local model version/checkpoint as the reference research if available; document any mismatch. Mock scores are only pipeline smoke checks, never reported as J/F1 results.

The earlier paid 1,540-question run cost about $1.12 including reader/judge; scaling that observed cost to roughly 282 questions x two arms estimates **about $0.41**, not a quote or approval. Prices, lengths, and available shared responses may differ. Proposed initial total ceiling $0.75, subject to explicit approval in the execution session; calculate estimate against the finished private contexts and current provider rates before calls. No automatic retries or batch-to-live fallback. The per-request precheck reserves 10%+128 input token estimate padding and maximum output allocation at uncached rates, then records provider-reported usage. The provider's actual billed input can still differ; this is a conservative client precheck and not a provider-enforced spend ceiling. Use a service-side budget limit where available. Stop if a request is ambiguous, truncated, invalid JSON, or exceeds the approved cap; do not rerun blindly or report a partial cohort as complete.

The journal persists response text privately, hashes canonical request identity, and records attempt state before a call, actual cost and usage afterward. Identical prompts reuse a response. An unresolved started request blocks resumption pending reconciliation. A non-stop response blocks resume. The prior full-run baseline rows were saved privately per its report; inspect availability, compare exact prompt, model, role, context hash and question/gold before reuse. This script does not import the older raw cache automatically. If older baseline cache is unavailable or differs, regenerate and score the paired baseline; do not use the 61.35 aggregate as individual paired outcomes. The historical score is a reference, not the comparison control.

## Decision and deliverables

- Commit only metric-only scored rows, aggregate summary, safe manifest/provenance, actual rates and cost, and the analysis. Keep question/gold strings, original texts, prompts, generated answers, raw judge responses, provider request journals, API keys, and local paths private. Preserve private raw responses for reproducibility per project practice.
- If Hybrid3 fails to improve J or the interval is inconclusive, keep the previous recommendation to park the method. If J improves, evaluate the tradeoff in context recall/latency, then preregister a new held-out or non-multi-hop regression test before recommending changes. A category-only score is not the all-LoCoMo headline.
- Optional follow-up: gold-only oracle to diagnose reader ceiling, or two-hop variant, only if justified and separately approved. Do not add test-specific routing or use gold at retrieval time.
- No runtime, production defaults, canonical benchmark harness, or prior reports modified. Keep this draft pending results and owner review.

## Current validation

Two invented-fixture tests passed: native paired context construction, canonical mock reader/judge pipeline, budget and metric-only exports; malformed/empty pair rejection. Actual LoCoMo source/model, real judged results, and API execution remain pending. No calls or cost incurred in preparation.
