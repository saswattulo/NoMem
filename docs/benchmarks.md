# Benchmarks

Two kinds of numbers. **Retrieval** metrics need no LLM: did the evidence
turn come back from search, and did it reach the budgeted context? **Answer
accuracy** puts an LLM in the benchmark (never in NoMem) to answer from the
context and judge the answer. The step-by-step history is in
[`benchmarks/TRAJECTORY.md`](https://github.com/saswattulo/NoMem/blob/main/benchmarks/TRAJECTORY.md).

## Answer accuracy

gpt-4o-mini answers and judges, 1,000-token context, one run (2026-11-29;
`build_context()` re-measured 2026-11-30; LoCoMo NoMem rows re-measured
2026-12-01 with dates resolved).

| | LoCoMo J (1,540 q) | LongMemEval (500 q) |
| --- | --- | --- |
| NoMem search, packed | **73.3** | **76.0** |
| NoMem `build_context()` | 72.0 | 74.2 |
| Mem0 OSS (`infer=True`, real LLM extraction), packed | 69.4 | not run |
| Mem0 OSS (`infer=False`, raw turns, no LLM), packed | 60.9 | 70.4 |
| No memory | 3.3 | 9.2 |

`infer=True` is Mem0's normal pipeline: gpt-4o-mini extracts facts on every
`add` (2 turns per call, as Mem0's own LoCoMo evaluation does; each turn's
date is given as Mem0's observation date). Measured 2026-11-30: 3,011
extraction calls, 6,364 facts, $2.34. Real Mem0 beats NoMem on temporal
questions (75.4 vs 74.8) and open-domain (49.0 vs 45.8); NoMem leads on
single-hop (80.7 vs 73.8) and multi-hop (58.5 vs 56.4). Before NoMem resolved
relative dates with rules (2026-12-01), the temporal gap was 75.4 vs 68.5. LongMemEval with
`infer=True` would cost about $210 (one LLM call per turn over 247k turns),
so that column still compares against `infer=False` only.

`build_context()` scores a little lower because it keeps about 10% of the
budget for recent turns, which a live agent needs but a benchmark question
rarely does. It scored 62.5 and 70.0 before it considered 30 matches instead
of 5. See
[NoMem vs Mem0](comparison.md) for the published Mem0 numbers and why they
are not comparable.

## Retrieval

Current defaults, rules only and with Model2Vec (`potion-base-8M`), all
questions (2026-11-30):

| | Rules only | + Model2Vec |
| --- | --- | --- |
| LoCoMo search recall@5 (1,531 q) | 59.6% | **62.3%** |
| LoCoMo context recall, 1,000 tokens | 73.5% | **76.2%** |
| LongMemEval session recall@5 (470 q) | 89.7% | **93.3%** |
| LongMemEval turn recall@5 | 72.9% | **79.3%** |
| LongMemEval context recall, 1,000 tokens | 78.2% | **83.8%** |
| Query latency at 50k messages, p50 | 3 ms | 9 ms |
| Write throughput | ~3,000 msg/s | ~2,000 msg/s |
| Model calls per write | 0 | 1 embedding |

For reference, v0.1 (FTS5 only) had 50.9% LoCoMo recall@5 and 190 ms
queries at 50k messages. One user with 100k real messages (LongMemEval
turns, Model2Vec, `scope="user"`): `search` 34 ms and `build_context` 55 ms
at p50, 252 MB peak RSS; see [Scaling](scaling.md).

Also measured: all 8 planted facts recalled at 50k messages, 0 budget
overruns in 500 randomised trials, and 19 of 25 held-out fact updates caught
with 0 of 25 false flags.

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
