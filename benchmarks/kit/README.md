# Benchmark kit

A packaged, one-command way to reproduce NoMem's published numbers, or run
the same suite against a competitor, outside this project's own setup. This
wraps the scripts in [`benchmarks/`](..) — it adds pinned data, a single
entrypoint and a Docker image, not new metrics.

Scope this intentionally does **not** cover: it does not add a plugin system
for competitors (see [Adding a competitor](#adding-a-competitor) below for
what that takes instead), and it does not run anything paid without an
explicit flag.

## Quick start

```bash
# from the repo root, no API key, no cost (~1-2 minutes)
pip install -e ".[embed]"
benchmarks/kit/run.sh

# full LongMemEval (470 questions instead of 100), still free (~20-25 minutes)
benchmarks/kit/run.sh --full

# add the Mem0 OSS (infer=False) baseline, still free
pip install "mem0ai[nlp]" fastembed && python -m spacy download en_core_web_sm
benchmarks/kit/run.sh --mem0

# the paid answer-accuracy ("J") stage: real LLM calls, see Cost below
OPENAI_API_KEY=... benchmarks/kit/run.sh --qa --i-understand-the-cost
```

Or with Docker, with no local Python setup at all:

```bash
docker build -f benchmarks/kit/Dockerfile -t nomem-bench .
docker run --rm -v nomem-bench-data:/app/benchmarks/data nomem-bench
docker run --rm -e OPENAI_API_KEY -v nomem-bench-data:/app/benchmarks/data \
  nomem-bench --qa --i-understand-the-cost
```

The named volume caches the ~300 MB of fetched data across runs. Results land
in `benchmarks/results/*.json` (or in the container's `/app/benchmarks/results`
— mount that too if you want it on the host).

## What runs by default, and what doesn't

| Stage | Script | LLM calls | Cost | In `run.sh` by default |
| --- | --- | --- | --- | --- |
| Fetch data | `fetch_data.sh` | no | $0 | yes |
| Retrieval, contradictions, stress | `run_all.py` | no | $0 | yes |
| Mem0 OSS baseline (`infer=False`) | `mem0_bench.py` | no | $0 | only with `--mem0` |
| Answer-accuracy ("J"), NoMem + Mem0 `infer=False` + full-context + no-memory | `qa_bench.py --batch` | yes (answer + judge, `gpt-4o-mini`) | **~$0.20-0.50** (1,540 LoCoMo questions, `--batch`) | only with `--qa --i-understand-the-cost` |
| Confidence intervals on the above | `bootstrap_ci.py` | no | $0 | runs after `--qa` |
| Mem0 `infer=True` (real Mem0 pipeline, extraction on every write) | `qa_bench.py --systems ...,mem0-infer` | yes, on every `add` too | **~$2-4 for LoCoMo, ~$210 for all of LongMemEval** | never — run it yourself, see below |

## Cost

Figures are from real runs, logged in
[`docs/decisions.md`](../../docs/decisions.md) and
[`nomem-mem0-infer-run`](../../benchmarks/MEM0_COMPARISON.md); re-check them
before a large run since token prices and question counts can drift. All of
it is optional: the retrieval, contradiction and stress numbers (NoMem's main
claims: latency, RSS, recall) need no LLM and no API key at all.

* `--qa` (`nomem`, `nomem-search`, `full`, `none`, optionally `mem0`
  `infer=False`), `gpt-4o-mini`, `--batch` (OpenAI Batch API, half price),
  1,540 LoCoMo questions: **about $0.20-0.50**. Every answer and judge call is
  cached in `benchmarks/results/qa_cache.jsonl`, so an interrupted or re-run
  costs nothing for calls already made.
* `mem0-infer` (Mem0's real pipeline: an LLM extracts facts on every `add`,
  not only per question) is **not** run by the kit. It needs its own
  conversation-by-conversation ingest (no Batch API, state is in Mem0's RAM)
  and costs roughly $2-4 for LoCoMo, ~$210 for all of LongMemEval (`gpt-4o-mini`).
  Run it explicitly once you've confirmed the setup and cost:
  `OPENAI_API_KEY=... python benchmarks/qa_bench.py --systems nomem,nomem-search,mem0-infer,full,none`.
  See [`MEM0_COMPARISON.md`](../MEM0_COMPARISON.md) for the measured numbers
  and setup notes (rate limits, worker counts).
* `lme_qa_bench.py` (LongMemEval answer-accuracy, all 500 questions) is
  likewise not wired into `run.sh`; it's a separate, larger spend (`infer=False`
  is the only mode run against it so far — see `benchmarks/README.md`).

## Pinned data

`fetch_data.sh` pins both datasets to the commit in use when this kit was
built, so a run next year uses the same input as a run today:

* LoCoMo: `snap-research/locomo` @ `3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376`
* LongMemEval: `xiaowu0162/longmemeval-cleaned` @ `98d7416c24c778c2fee6e6f3006e7a073259d48f`

If either dataset is updated and NoMem's numbers should move to match, bump
the commit in `fetch_data.sh` and `benchmarks/README.md` together, delete
the cached files, and re-run.

## Marketing rules these numbers must follow

(See [`docs/decisions.md`](../../docs/decisions.md) for the full reasoning.)

* Never claim "SOTA" or compare to Mem0's published managed-platform scores
  (92.5 / 94.4) — those run a different, non-reproducible pipeline at ~7x the
  token budget. Only `mem0_bench.py` and `qa_bench.py`'s like-for-like runs
  are comparable.
* Present accuracy gains as parity with confidence intervals
  (`bootstrap_ci.py`), not as a universal win: NoMem's lead is clear on
  overall and single-hop questions, and within noise on multi-hop, temporal
  and open-domain.
* Lead with cost and latency (NoMem makes no LLM calls in its own pipeline;
  $0 per write, single-digit-millisecond adds and searches), not accuracy
  alone — see `docs/performance.md`.
* Label every Mem0 row with its mode (`infer=True` or `infer=False`); they
  are not interchangeable and `infer=False` is not how Mem0 is meant to run.

## Adding a competitor

There's no plugin interface (yet) — a new competitor is a few lines in the
same places Mem0's two modes (`mem0`, `mem0-infer`) already live, using them
as the template:

1. **Retrieval-only comparison** (`benchmarks/mem0_bench.py`): add a runner
   class alongside `Mem0Runner` with `.fresh()`, `.add(mem, role, text,
   timestamp, user_id)` and `.search(mem, query, k, user_id)`, and a
   `--system` choice that selects it. This gets you LoCoMo/LongMemEval
   recall@k and context recall against NoMem, no LLM, no cost — the
   comparison in `MEM0_COMPARISON.md` started here.
2. **Answer-accuracy ("J")** (`benchmarks/qa_bench.py`): add your system's
   name to the `SYSTEMS` tuple near the top of the file, and a branch in
   `build_contexts()` (see the existing `if mem0 is not None:` branch) that
   ingests each conversation and produces a packed context string per
   question the same way `mem0`'s branch does — same token budget
   (`ApproxCounter`), same packing (`_pack`), same evidence questions.
   `--stage contexts` lets you build and inspect contexts with no API key
   before spending anything on the answer/judge stage.
3. Add the new system's row to `docs/_accuracy_table.md`, the README
   results table (`benchmarks/make_results_chart.py`) and a `docs/decisions.md`
   entry once you have numbers, following the existing Mem0 rows as the
   format to match — including labeling any inference/extraction mode the
   competitor has, per the marketing rule above.
