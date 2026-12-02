# Latency, footprint and cost

How fast NoMem writes and reads, how much memory and disk it uses, and what
each operation costs, measured against Mem0 OSS on the same LoCoMo data. The
quality side of the comparison (recall and LLM-judged answer accuracy) is in
[NoMem vs Mem0](comparison.md).

Measured on 2026-11-30 with `benchmarks/perf_bench.py` on a 4-CPU x86_64
cloud container (15.7 GB RAM, Python 3.13), NoMem from main on that day (after 0.3.0, before 0.4.0; the code measured
shipped in 0.4.0, and 0.4.0 has since made writes faster on large stores, see
[Scaling](scaling.md)) and `mem0ai` 2.2.1.
Raw output:
[`benchmarks/perf_results.json`](https://github.com/saswattulo/NoMem/blob/main/benchmarks/perf_results.json).

## Summary

On one LoCoMo conversation (419 turns, 152 questions), every system writing to disk:

| | NoMem (default, Model2Vec) | NoMem (keyword only) | Mem0 `infer=False` | Mem0 `infer=True` (gpt-4o-mini) |
| --- | --- | --- | --- | --- |
| `add` p50 / p95 | **2.7 / 5.0 ms** | 2.6 / 4.4 ms | 6.5 / 10.9 ms | 1,385 / 2,486 ms |
| `search(k=10)` p50 / p95 | 2.8 / 4.4 ms | **2.0 / 2.8 ms** | 12.7 / 17.8 ms | 24.2 / 37.1 ms |
| Question to 1,000-token context, p50 / p95 | 8.8 / 12.5 ms (`build_context`)\* | 7.6 / 9.2 ms (`build_context`)\* | 18.3 / 23.4 ms (search + pack) | 30.3 / 41.6 ms (search + pack) |
| Time to ingest the conversation | 1.3 s | 1.1 s | 3.5 s | **10.2 min** |
| RSS after start-up / after the run | 125 / 137 MB | **35 / 45 MB** | 185 / 330 MB | 184 / 333 MB |
| Disk per stored turn | 2.5 KB | **1.1 KB** | 4.7 KB | 8.1 KB |
| Start-up (imports + model load) | 0.49 s | 0.06 s | 1.25 s | 1.33 s |
| LLM calls | 0 | 0 | 0 | 419 (one per `add`) |
| API cost per 1,000 `add`s | $0 | $0 | $0 | **$0.77** ($1.30 without prompt caching) |

\* `build_context` re-measured on 2026-11-30, after it moved from 5 to 30
candidate matches (LoCoMo J 62.5 -> 70.7). It was about 4 ms before. The other
rows and `perf_results.json` are from the earlier run.

In short: NoMem writes about 2.5x faster than Mem0 without its LLM and
about 500x faster than Mem0 with it, searches 4-6x faster, needs a quarter
to a third of the RAM, and stores each turn in half the disk or less. Its
only per-operation cost is CPU time.

## All ten conversations

The no-LLM systems also ran on the whole of LoCoMo (5,882 turns, 1,540
questions in categories 1-4). Mem0 with its LLM was run on conversation 0
only, to keep the API spend small.

| | NoMem (default) | NoMem (keyword only) | Mem0 `infer=False` |
| --- | --- | --- | --- |
| `add` p50 / p95 / mean | 2.7 / 5.3 / 3.1 ms | 2.4 / 4.2 / 2.6 ms | 6.7 / 10.6 / 7.3 ms |
| `search(k=10)` p50 / p95 | 3.4 / 5.0 ms | 2.4 / 3.8 ms | 15.1 / 23.1 ms |
| Search + pack 1,000 tokens, p50 / p95 | 6.1 / 8.7 ms | 5.2 / 7.5 ms | 20.9 / 30.8 ms |
| `build_context` p50 / p95\* | 8.9 / 12.6 ms | 7.8 / 10.7 ms | |
| Peak RSS (10 stores open at once) | 227 MB | 56 MB | 332 MB |
| Disk, all 10 stores | 13.8 MB (2.3 KB/turn) | 5.7 MB (1.0 KB/turn) | 27.2 MB (4.6 KB/turn) |
| CPU time for the whole run | 31 s | 25 s | 84 s |

## What Mem0's LLM costs

With `infer=True`, mem0ai 2.x makes one extraction call per `add`. Its
prompt carries the extraction instructions, the last 10 messages and the 10
most similar existing memories, so it is large even for a one-line turn:

| gpt-4o-mini, LoCoMo conversation 0 | |
| --- | --- |
| Calls | 419 (all during `add`; `search` made none) |
| Prompt tokens | 3,520,167 (8,401 per `add`), 83% served from OpenAI's prompt cache |
| Completion tokens | 26,442 (63 per `add`) |
| LLM call latency p50 / p95 / p99 | 1.34 / 2.43 / 3.45 s |
| Cost | $0.32 for 419 turns, **$0.77 per 1,000 adds** |
| Memories produced | 460 facts from 419 turns |

Scaled up at the same rate, ingesting all of LoCoMo through Mem0's LLM path
would cost about $4.50 and take about 2.4 hours of sequential calls; a
million turns would cost about $770 at gpt-4o-mini prices (more with a larger
model: gpt-4.1-mini list prices are 2.7x higher). Prices used: $0.15 per 1M
input tokens, $0.075 per 1M cached input tokens, $0.60 per 1M output tokens.
NoMem has no equivalent line item: the same 419 turns took 2.6 CPU-seconds.

## How it was measured

* **Data**: LoCoMo `locomo10.json`. Each turn is one `add` of
  `"Speaker: text"` as a user message with the session's timestamp, exactly
  as `mem0_bench.py` does. Questions in categories 1-4 are asked after the
  conversation is ingested.
* **Same embedding model**: both Mem0 modes use NoMem's default
  `minishlab/potion-base-8M`, so no OpenAI embedding calls are made and the
  embedding cost is the same for everyone. Mem0's own default,
  `text-embedding-3-small`, would add a network round trip to every `add` and
  `search`.
* **Storage**: NoMem writes to a SQLite file (`db=path`). Mem0 uses its
  default local Qdrant with `on_disk=True` plus its history SQLite file.
  Disk is the size of those files after the run. NoMem's `add` is slower here
  (2.7 ms) than in the in-memory retrieval benchmarks (0.5-0.7 ms) because
  every write is committed to disk.
* **Latency**: wall time of each call with `time.perf_counter`. Context
  latency is `build_context(query)` for NoMem (its real API) and, for both
  systems, `search(k=100)` packed best-first into 1,000 `ApproxCounter`
  tokens, which is how an app would use Mem0.
* **Memory**: each system runs in its own process. RSS is read with `psutil`
  after start-up (imports, embedder loaded) and after all writes and
  queries; peak is `ru_maxrss`. Mem0's figure includes Qdrant's local client
  and spaCy's `en_core_web_sm`, which `mem0ai[nlp]` uses for BM25. The
  ten-conversation runs keep all ten stores open, so RSS there is for ten
  stores.
* **Tokens**: Mem0's OpenAI client is wrapped, and the `usage` of every
  chat completion is summed, including cached prompt tokens.
* **One run, one machine.** The container shares hardware with other jobs,
  so treat differences under ~20% as noise. The ratios between systems were
  stable across the smoke runs.

## Run it yourself

```bash
pip install -e ".[embed]" "mem0ai[nlp]" psutil
python -m spacy download en_core_web_sm
curl -L -o benchmarks/data/locomo10.json \
  https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
export OPENAI_API_KEY=...   # only for mem0-infer; skipped if unset
python benchmarks/perf_bench.py --all --json benchmarks/results/perf.json
```

`--all` runs NoMem (default and keyword-only) and Mem0 `infer=False` on all
ten conversations and on conversation 0, then Mem0 `infer=True` on
conversation 0 (`--infer-convs` to change, `--llm` for another OpenAI
model). The whole run took about 15 minutes here, almost all of it Mem0's LLM
calls, and costs about $0.32. One system at a time:

```bash
python benchmarks/perf_bench.py --system nomem --convs 0-9
python benchmarks/perf_bench.py --system mem0-infer --convs 0 --turn-limit 100
```
