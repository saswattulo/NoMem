"""Paired native-context validation of the opt-in adaptive Top-K implementation.

Uses the same histories, evidence labels, and counters for fixed 30 and auto.
Each context call runs the real retriever, with no candidate caching.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

import locomo_bench as loc
import longmemeval_bench as lme
from nomem import ApproxCounter, NoMem
from nomem.embed import Model2VecEmbedder

BUDGETS = (1000, 2000, 4000)
DEPTHS = {1000: 30, 2000: 50, 4000: 100}
_EMBEDDER = None


def memory(session_id, model):
    global _EMBEDDER
    if model and _EMBEDDER is None:
        _EMBEDDER = Model2VecEmbedder(model)
    return NoMem(counter=ApproxCounter(), session_id=session_id, embedder=_EMBEDDER)


def evaluate(mem, qid, question, evidence, index):
    gold = {m.id: m for m in evidence}
    results = []
    for budget in BUDGETS:
        mem.max_tokens = budget
        # Alternate ordering to mitigate warm-cache timing effects.
        modes = (30, "auto") if index % 2 == 0 else ("auto", 30)
        pair = {}
        for mode in modes:
            mem.retrieval_top_k = mode
            start = time.perf_counter()
            ctx = mem.build_context(query=question)
            elapsed_ms = (time.perf_counter() - start) * 1000
            assert ctx.tokens_used <= budget, (qid, budget, mode)
            found = sum(m.content in ctx.text or m.dated_content in ctx.text for m in gold.values())
            if mode == "auto":
                assert any(
                    f"automatic retrieval_top_k={DEPTHS[budget]} " in e.detail
                    for e in ctx.log
                ), (qid, budget)
            pair[mode] = ctx
            results.append({
                "qid": qid, "mode": str(mode), "budget": budget,
                "recall": found / len(gold), "all": int(found == len(gold)),
                "tokens": ctx.tokens_used, "ms": elapsed_ms,
            })
        if budget == 1000:
            assert pair[30].messages == pair["auto"].messages, (qid, budget)
            assert pair[30].tokens_used == pair["auto"].tokens_used
    return results


def locomo_task(index, item, model):
    with closing(memory(f"conv{index}", model)) as mem:
        messages, _ = loc.ingest(mem, item["conversation"])
        rows = []
        for j, qa in enumerate(item["qa"]):
            if qa.get("category") not in loc.CATEGORIES:
                continue
            gold = [messages[e] for e in qa.get("evidence", []) if e in messages]
            if gold:
                rows.extend(evaluate(mem, f"{index}:{j}", qa["question"], gold, j))
        return rows


def lme_task(index, item, model):
    with closing(memory(item["question_id"], model)) as mem:
        _, gold, _ = lme.ingest(mem, item)
        if not gold:
            return []
        with lme._clock(lme._parse_date(item["question_date"])):
            return evaluate(mem, item["question_id"], item["question"], gold, index)


def summarize(rows):
    def median95(times):
        times = sorted(times)
        return round(statistics.median(times), 3), round(times[min(len(times) - 1, int(.95 * len(times)))], 3)

    result = []
    for budget in BUDGETS:
        for mode in ("30", "auto"):
            subset = [r for r in rows if r["budget"] == budget and r["mode"] == mode]
            p50, p95 = median95([r["ms"] for r in subset])
            result.append({
                "budget": budget, "mode": mode, "top_k": 30 if mode == "30" else DEPTHS[budget],
                "questions": len(subset),
                "evidence_recall_pct": round(100 * statistics.fmean(r["recall"] for r in subset), 4),
                "all_evidence_pct": round(100 * statistics.fmean(r["all"] for r in subset), 4),
                "mean_tokens": round(statistics.fmean(r["tokens"] for r in subset), 2),
                "build_p50_ms": p50, "build_p95_ms": p95,
                "overruns": sum(r["tokens"] > budget for r in subset),
            })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Optional local Model2Vec model directory")
    parser.add_argument("--dataset", choices=["locomo", "longmemeval"], required=True)
    parser.add_argument("--limit", type=int, default=100, help="LongMemEval answerable sample size")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.dataset == "locomo":
        data = json.loads(loc.DEFAULT_DATA.read_text())
        task = locomo_task
    else:
        data = lme.select(json.loads(lme.DEFAULT_DATA.read_text()), args.limit)
        task = lme_task
    rows = []
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(task, i, item, args.model) for i, item in enumerate(data)]
        for i, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if i % 10 == 0 or i == len(data):
                print(f"{args.dataset}: {i}/{len(data)} ({time.perf_counter() - start:.1f}s)", flush=True)
    args.out.write_text(json.dumps({
        "dataset": args.dataset, "embedder": "model2vec" if args.model else "none",
        "workers": args.workers, "wall_seconds": round(time.perf_counter() - start, 2),
        "results": summarize(rows),
    }, indent=2) + "\n")
    print(args.out.read_text())


if __name__ == "__main__":
    main()
