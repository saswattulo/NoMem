# Benchmarks

NoMem is LLM-free, so it is measured with metrics that need no LLM either. The one exception is `qa_bench.py`, which puts an LLM in the evaluation (never in NoMem) to produce the answer-accuracy score other memory layers publish.

| Script | What it measures |
| --- | --- |
| `locomo_bench.py` | Retrieval quality on [LoCoMo](https://github.com/snap-research/locomo): did the evidence turn for each question make it into the top-k search results, and into the token-budgeted context? |
| `longmemeval_bench.py` | Retrieval quality on [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (`longmemeval_s`, 470 answerable questions, each with its own ~500-turn history): are the evidence sessions and turns in the top-k results, and in the budgeted context? A second benchmark so gains are not tuned to LoCoMo alone. |
| `stress.py` | Write and query latency at 1k / 10k / 50k / 100k messages, planted-fact recall at scale, and budget invariants under randomised configs. |
| `updates_bench.py` | Contradictions: does a newer memory that changes an older one get linked to it (40 tuned; 20, 25, 30 and 30 dev; plus a negation set of 36 dev and 20 sealed held-out cases, safety slots counted apart), are both shown in context with a conflict marker, and how often do look-alike pairs (191 controls) or real LoCoMo chat get flagged by mistake? |
| `mem0_bench.py` | Mem0 (mem0ai OSS, `infer=False`, no LLM) and NoMem through the same LoCoMo and LongMemEval questions, with identical context packing. Results and the published-vs-measured caveats are in [`MEM0_COMPARISON.md`](MEM0_COMPARISON.md). |
| `qa_bench.py` | End-to-end answer accuracy on LoCoMo, the LLM-judged **J** score Mem0 publishes: an LLM answers each question from a system's context and an LLM judge grades it, with Mem0's own prompts and model. Runs NoMem (`build_context` and packed search), Mem0 OSS without its LLM (`mem0`, `infer=False`) and with it (`mem0-infer`, `infer=True`, paid), the whole conversation and no memory through the same pipeline. `--batch` sends answers and judges through the OpenAI Batch API at half price. The LLM is in the harness only; needs `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` (the context stage, `--stage contexts`, does not). See [`MEM0_COMPARISON.md`](MEM0_COMPARISON.md#end-to-end-answer-accuracy-llm-judged-j). |
| `lme_qa_bench.py` | The same answer-accuracy score on LongMemEval (all 500 questions, abstention included): LongMemEval's own reader and per-type judge prompts, verbatim, with NoMem (`build_context` and packed search), Mem0 OSS and no memory at the question's date. Contexts and LLM replies are saved per question, so an interrupted run resumes. |
| `bootstrap_ci.py` | 95% confidence intervals for the answer-accuracy results, from a paired bootstrap over questions on the `*_rows.jsonl` files `qa_bench.py` and `lme_qa_bench.py` write: each system's score and every pairwise gap, optionally per question type. No LLM calls. |
| `perf_bench.py` | Latency (add, search, context p50/p95), RSS, disk per turn and LLM tokens/cost per operation for NoMem and Mem0 OSS (`infer=False`, and `infer=True` with gpt-4o-mini on a sample) on LoCoMo, each system in its own process. Results in [`docs/performance.md`](../docs/performance.md). |
| `scale_bench.py` | One user with 100,000 real LongMemEval turns: query latency, vector recall of the IVF index against exact search, evidence recall, RSS and disk. Results in [`docs/scaling.md`](../docs/scaling.md) and `scale_results.json`. |
| `run_all.py` | Runs all four (LongMemEval on an even spread of 100 questions) and prints one summary line per metric (used to build `TRAJECTORY.md`). |

## Data

Neither dataset is committed (LoCoMo is CC BY-NC 4.0; LongMemEval is 265 MB).
Fetch them once, pinned to the commits below so every run uses the exact
same files (each benchmark is skipped if its file is missing):

```bash
curl -L -o benchmarks/data/locomo10.json \
  https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json
curl -L -o benchmarks/data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json
```

`benchmarks/kit/fetch_data.sh` runs the same two pinned fetches (and verifies
the resulting file sizes), for scripted or Docker use; see
[`benchmarks/kit/README.md`](kit/README.md) for a packaged, reproducible way
to run this whole suite, including against a new competitor.

## Run

```bash
python benchmarks/run_all.py            # everything, ~1-2 minutes
python benchmarks/locomo_bench.py       # retrieval quality only
python benchmarks/longmemeval_bench.py  # all 470 LongMemEval questions, ~20 minutes
python benchmarks/run_all.py --longmemeval-limit 0  # everything, full LongMemEval
python benchmarks/stress.py --quick     # latency + invariants, smaller scale
python benchmarks/run_all.py --embedder model2vec   # same, with the vector ranker
python benchmarks/run_all.py --embedder hashing --vector-weight 0.5  # ablations
python benchmarks/cross_session_bench.py  # one NoMem session per source session, scope="user"
```

`--embedder model2vec` needs `pip install nomem[embed]` and downloads
`minishlab/potion-base-8M` (~30 MB) from Hugging Face once.

LongMemEval's official score is QA accuracy judged by an LLM, so NoMem
reports the benchmark's retrieval metrics instead: turn recall@k (evidence
turns marked `has_answer`), session recall@k (turns collapsed to their
sessions, best turn first) and `all@k` (every evidence session in the top k).
Its 30 abstention questions are excluded, and each question is asked at its
own `question_date`, so relative dates and recency resolve as the dataset
intends.

LoCoMo category 5 (adversarial, unanswerable) questions are excluded because they
have no evidence turn. All runs use the deterministic `ApproxCounter` so
numbers are reproducible.
