# Benchmarks

Two kinds of numbers. **Retrieval** metrics need no LLM: did the evidence
turn come back from search, and did it reach the budgeted context? **Answer
accuracy** puts an LLM in the benchmark (never in NoMem) to answer from the
context and judge the answer. The step-by-step history is in
[`benchmarks/TRAJECTORY.md`](https://github.com/saswattulo/NoMem/blob/main/benchmarks/TRAJECTORY.md).

For a controlled comparison of context budgets, adaptive Top-K, archival
allocation and packing—and how to select settings for your own workload—see
[Choosing hyperparameters](tuning.md#4-what-the-benchmark-tells-us).

## Answer accuracy

gpt-4o-mini answers and judges, 1,000-token context, one run at temperature 0.
This is the current, final number for each row; see
[CHANGELOG](https://github.com/saswattulo/NoMem/blob/main/CHANGELOG.md) for
how it moved over past releases.

--8<-- "docs/_accuracy_table.md"

`infer=True` is Mem0's normal pipeline: gpt-4o-mini extracts facts on every
`add` (2 turns per call, as Mem0's own LoCoMo evaluation does; each turn's
date is given as Mem0's observation date). By question type, NoMem's
single-hop lead is clear; multi-hop, temporal and open-domain are within
noise (bootstrap 95% intervals, `benchmarks/bootstrap_ci.py`). LongMemEval
with `infer=True` would cost about $210 (one LLM call per turn over 247k
turns), so that column compares against `infer=False` only.

`build_context()` scores a little lower than plain search because it keeps
about 10% of the budget for recent turns, which a live agent needs but a
benchmark question rarely does. See [NoMem vs Mem0](comparison.md) for the
published Mem0 numbers and why they are not comparable.

## Opt-in: larger budget, deeper retrieval

The numbers above are the 1,000-token default. A separate, one-off sweep
(not a new default, not re-validated on LongMemEval) tried larger context
budgets together with deeper retrieval on LoCoMo, using `qa_bench.py`'s
`--retrieval-top-k`/`--search-pool` flags (PR #76):

| Budget | `retrieval_top_k` / pool | LoCoMo J | F1 |
| --- | --- | --- | --- |
| 1,000 (default) | 30 / 100 | 74.9 | 54.4 |
| 2,000 | 50 / 100 | 77.4 | 55.9 |
| 4,000 | 100 / 100 | 78.0 | 55.5 |
| **4,000** | **200 / 200** | **78.5** | **56.3** |
| 8,000 | 200 / 200 | 77.4 (regresses) | 55.0 |

J improves with budget and retrieval depth up to 4,000 tokens, peaks at
`retrieval_top_k=200`, then *drops* at 8,000 tokens — almost entirely a
temporal-category regression (78.8 to 73.5), a lost-in-the-middle-style
effect rather than a bug. This sweep didn't set `archival_ratio`, so it
ran at the constructor's 0.3 default throughout. The opt-in
`NoMem.deep_retrieval()` preset (see [Configuration](configuration.md))
ships the best config above (4,000 tokens, `retrieval_top_k=200`, pool
200) plus `archival_ratio="auto"`, which wasn't part of this sweep.
Scored on its own on 2026-12-26: **77.92 J, 56.22 F1** — essentially flat
vs. the 78.5/56.3 above, so `archival_ratio="auto"` makes little
difference to LoCoMo at this budget/depth. Plain `NoMem()` still
defaults to the 1,000-token config above. Full
methodology: [research/2026-12-21-locomo-budget-qa-sweep.md](https://github.com/saswattulo/NoMem/blob/main/research/2026-12-21-locomo-budget-qa-sweep.md),
[research/2026-12-26-deep-retrieval-qa-run/](https://github.com/saswattulo/NoMem/blob/main/research/2026-12-26-deep-retrieval-qa-run/README.md).

## Retrieval

Current defaults, rules only and with Model2Vec (`potion-base-8M`), all
questions. `benchmarks/run_all.py --longmemeval-limit 0`, 4 CPUs. These
retrieval numbers are unaffected by the Unicode, negation and server
robustness work in later releases (see CHANGELOG), so they are not re-dated
with every release. A post-merge regression check (rules only, no
Model2Vec) after the 2026-12-21 archival-allocation and cost-aware-packing
PRs re-measured LoCoMo context recall at 77.3% and LongMemEval context
recall at 77.3%, consistent with no regression from either opt-in feature
(both are off by default); see
[research/2026-12-21-post-merge-sweep](https://github.com/saswattulo/NoMem/blob/main/research/2026-12-21-post-merge-sweep/README.md).

| | Rules only | + Model2Vec |
| --- | --- | --- |
| LoCoMo search recall@5 (1,531 q) | 61.5% | **63.8%** |
| LoCoMo context recall, 1,000 tokens | 73.9% | **77.1%** |
| LongMemEval session recall@5 (470 q) | 89.8% | **93.4%** |
| LongMemEval turn recall@5 | 72.6% | **79.3%** |
| LongMemEval context recall, 1,000 tokens | 78.2% | **83.6%** |
| Query latency at 50k messages, p50, in memory | 2.3 ms | 6.7 ms |
| Write throughput, in memory, short messages | ~3,800 msg/s | ~2,400 msg/s |
| Model calls per write | 0 | 1 embedding |

Recall@5 asks whether the evidence turn is among the top 5 results. What an
app hands its model is the packed context, about 30 matches in 1,000
tokens, which is what context recall measures and what the answer-accuracy
scores above are built on. Writes and queries here run in memory on
`stress.py`'s short messages; on disk a write takes about 3 ms
([Performance](performance.md)), and with 100,000 long real turns a store
takes about 130 writes per second ([Scaling](scaling.md)).

For reference, v0.1 (FTS5 only) had 50.9% LoCoMo recall@5 and 190 ms
queries at 50k messages. One user with 100k real messages (LongMemEval
turns, Model2Vec, `scope="user"`): `search` 34 ms and `build_context` 55 ms
at p50, 252 MB peak RSS; see [Scaling](scaling.md).

Also measured: all 8 planted facts recalled at 50k messages, 0 budget
overruns in 500 randomised trials, 21 of 30 held-out fact updates caught
with 0 of 30 false flags, and 19 of 20 held-out negated updates ("I don't
work at Google anymore") caught with 0 of 20 false flags.

## Cross-session recall

The runs above keep a whole history in one session. `cross_session_bench.py`
stores each LoCoMo session (27 per conversation on average) and each
LongMemEval haystack session (48 per question) as its own NoMem session of
the same user, then asks every question from a new, empty session with
`scope="user"`. LongMemEval is the 100-question spread (2026-11-30).

| | One session | `scope="user"` from a new session | Old scope, asked from the last session |
| --- | --- | --- | --- |
| LoCoMo search recall@5, rules only | 59.6% | 59.7% | 2.0% |
| LoCoMo context recall, rules only | 73.5% | 72.7% | 2.6% |
| LoCoMo search recall@5, + Model2Vec | 62.3% | 62.2% | 2.1% |
| LoCoMo context recall, + Model2Vec | 76.2% | 75.4% | 2.6% |
| LongMemEval turn recall@5, rules only | 72.0% | 72.0% | 1.0% |
| LongMemEval context recall, rules only | 77.2% | 76.2% | 1.0% |
| LongMemEval turn recall@5, + Model2Vec | 78.7% | 78.7% | 2.0% |
| LongMemEval context recall, + Model2Vec | 82.6% | 82.7% | 2.0% |

Splitting a history into sessions costs nothing with `scope="user"`; the
small context-recall differences come from the new session's empty recent
window and from neighbouring turns no longer crossing session boundaries.
With the default `scope="session"`, only the current session's evidence can
be found.

## Datasets

- **[LoCoMo](https://github.com/snap-research/locomo):** 10 long multi-session
  conversations (5,882 turns), questions in four categories. Adversarial
  questions (no evidence turn) are excluded.
- **[LongMemEval](https://github.com/xiaowu0162/LongMemEval)**
  (`longmemeval_s`): each question has its own ~500-turn history and is asked
  at its own `question_date`.
- **Stress** (`stress.py`): latency at 1k-50k messages, planted facts, budget
  invariant.
- **Updated facts** (`updates_bench.py`): are contradicting memories linked,
  and how often are look-alikes flagged by mistake?

## Running them

```bash
pip install -e ".[embed]"
curl -L -o benchmarks/data/locomo10.json \
  https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
curl -L -o benchmarks/data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json

python benchmarks/run_all.py                         # ~1-2 minutes
python benchmarks/run_all.py --embedder model2vec    # with vectors
python benchmarks/run_all.py --longmemeval-limit 0   # all 470 LongMemEval questions
python benchmarks/cross_session_bench.py             # one session per source session

# answer accuracy (needs OPENAI_API_KEY)
python benchmarks/qa_bench.py --systems nomem,nomem-search,mem0,none
# real Mem0, LLM extraction on every add (paid, ~$2.55 with --batch)
python benchmarks/qa_bench.py --systems mem0-infer --turns-per-add 2 --max-usd 2.9 --batch
python benchmarks/lme_qa_bench.py --systems nomem,nomem-search,mem0,none
```

Retrieval runs use the deterministic `ApproxCounter`, so they are
reproducible. Known weak spots are listed in
[Design and research](research.md#known-gaps).
