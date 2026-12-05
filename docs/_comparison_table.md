| Same questions, no LLM on either side | NoMem | Mem0 (OSS 2.2.1, `infer=False`) |
| --- | --- | --- |
| LoCoMo search recall@5 (potion-base-8M) | **62.3%** | 55.9% |
| LoCoMo search recall@5 (bge-small) | **63.9%** | 59.1% |
| LongMemEval session recall@5 | **92.5%** | 92.2% |
| LongMemEval turn recall@5 | **78.7%** | 69.0% |
| Write latency, p50, on disk | **2.7 ms** | 6.5 ms |
| Search latency (k=10), p50, on disk | **2.8 ms** | 12.7 ms |
| LLM calls per write as normally used | **0** | 1 (Mem0's default `infer=True`) |

Recall measured 2026-11-28 with `benchmarks/mem0_bench.py`, both systems in
the same run (NoMem between 0.3.0 and 0.4.0; current main scores 63.8% on the first
row); latency 2026-11-30 with `benchmarks/perf_bench.py` on one
LoCoMo conversation written to disk (details in [Performance](performance.md)).
Recall@5 asks whether the single evidence turn is among the top 5 results. The
context an app actually hands its model packs about 30 matches into 1,000
tokens, and holds the evidence for about three LoCoMo questions in four
(context recall in [Benchmarks](benchmarks.md#retrieval)). That is why a
recall@5 near 60% still yields 74.2 answer accuracy.
