"""Full native factorial validation of NoMem retrieval policies.

Compare five policies on all eligible evidence-labelled histories at 1k, 2k and 4k.
Every context call uses real retrieval and exact active-counter admission; no cached hits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import hashlib
import json
from pathlib import Path
import platform
import re
from unittest.mock import patch
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]

import locomo_bench as loc
import longmemeval_bench as lme
from nomem import ApproxCounter, NoMem
from nomem.embed import Model2VecEmbedder

BUDGETS = (1000, 2000, 4000)
# The four adaptive-Top-K arms form the allocation × packing factorial.
# Legacy is an additional original-default control, not a full 2^3 grid.
POLICIES = {
    "legacy": (30, .3, "rank"),
    "adaptive_k": ("auto", .3, "rank"),
    "adaptive_k_archive": ("auto", "auto", "rank"),
    "adaptive_k_cost": ("auto", .3, "cost"),
    "combined": ("auto", "auto", "cost"),
}
_EMBEDDER = None


def memory(session_id, model):
    global _EMBEDDER
    if model and _EMBEDDER is None:
        _EMBEDDER = Model2VecEmbedder(model)
    return NoMem(counter=ApproxCounter(), session_id=session_id, embedder=_EMBEDDER, retrieval_top_k="auto")


def evaluate(mem, qid, question, evidence, index, question_type):
    gold = {m.id: m for m in evidence}
    results = []
    original_search = mem.search_hits
    for budget in BUDGETS:
        mem.max_tokens = budget
        # Rotate the first arm and alternate direction to reduce order bias.
        modes = list(POLICIES)
        if index % 2:
            modes.reverse()
        shift = index % len(modes)
        modes = modes[shift:] + modes[:shift]
        pair = {}
        rankings = {}
        for mode in modes:
            mem.retrieval_top_k, mem.archival_ratio, mem.packing_strategy = POLICIES[mode]
            search_calls = []

            def traced_search(*args, **kwargs):
                start = time.perf_counter()
                hits = original_search(*args, **kwargs)
                search_calls.append((hits, (time.perf_counter() - start) * 1000))
                return hits

            with patch.object(mem, "search_hits", side_effect=traced_search):
                start = time.perf_counter()
                ctx = mem.build_context(query=question)
                elapsed_ms = (time.perf_counter() - start) * 1000
            assert len(search_calls) == 1, (qid, budget, mode)
            hits, search_ms = search_calls[0]
            ids = [h.message.id for h in hits]
            rankings[mode] = [(h.message.id, h.score, h.reasons) for h in hits]
            assert ctx.tokens_used <= budget, (qid, budget, mode)
            actual = sum(mem.counter.count_message(m["role"], m["content"])
                         for m in ctx.messages)
            assert actual == ctx.tokens_used, (qid, budget, mode, actual, ctx.tokens_used)
            found = sum(m.content in ctx.text or m.dated_content in ctx.text for m in gold.values())
            retrieved = {e.ref for e in ctx.log if e.action == "retrieved" and e.ref is not None}
            recent = {e.ref for e in ctx.log if e.action == "added" and e.tier == "working" and e.ref is not None}
            assert not retrieved & recent, (qid, budget, mode)
            boosted = False
            if mem.archival_ratio == "auto":
                detail = next(e.detail for e in ctx.log if e.detail.startswith("automatic archival cap="))
                chosen, base, ceiling = map(int, re.search(
                    r"cap=(\d+) tok \(base=(\d+), max=(\d+);", detail).groups())
                assert base <= chosen <= ceiling
                boosted = chosen > base
            usage = ctx.usage()
            pair[mode] = ctx
            results.append({
                "qid": qid, "question_type": question_type, "mode": mode, "budget": budget,
                "recall": found / len(gold), "all": int(found == len(gold)),
                "search_r5": len(gold.keys() & set(ids[:5])) / len(gold),
                "search_r10": len(gold.keys() & set(ids[:10])) / len(gold),
                "search_rk": len(gold.keys() & set(ids)) / len(gold),
                "tokens": ctx.tokens_used, "ms": elapsed_ms, "search_ms": search_ms,
                "recent_tokens": usage["recent"], "retrieved_tokens": usage["retrieved"],
                "boosted": boosted,
            })
        # Every adaptive-Top-K arm must get the same ranking before packing.
        assert all(rankings[m] == rankings["adaptive_k"] for m in POLICIES if m != "legacy")
        if budget <= 2000:
            assert pair["adaptive_k"].messages == pair["adaptive_k_archive"].messages
            assert pair["adaptive_k_cost"].messages == pair["combined"].messages
        if budget == 1000:
            assert pair["legacy"].messages == pair["adaptive_k"].messages
        for row in results[-len(POLICIES):]:
            row["changed_vs_legacy"] = pair[row["mode"]].messages != pair["legacy"].messages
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
                rows.extend(evaluate(mem, f"{index}:{j}", qa["question"], gold, j, loc.CATEGORIES[qa["category"]]))
        return rows


def lme_task(index, item, model):
    with closing(memory(item["question_id"], model)) as mem:
        _, gold, _ = lme.ingest(mem, item)
        if not gold:
            return []
        with lme._clock(lme._parse_date(item["question_date"])):
            return evaluate(mem, item["question_id"], item["question"], gold, index, item["question_type"])


def summarize(rows):
    def median95(times):
        times = sorted(times)
        return round(statistics.median(times), 3), round(times[min(len(times) - 1, int(.95 * len(times)))], 3)

    result = []
    for budget in BUDGETS:
        for mode in POLICIES:
            subset = [r for r in rows if r["budget"] == budget and r["mode"] == mode]
            p50, p95 = median95([r["ms"] for r in subset])
            result.append({
                "budget": budget, "mode": mode, "top_k": 30 if mode == "legacy" or budget <= 1000 else 50 if budget <= 2000 else 100,
                "questions": len(subset),
                "evidence_recall_pct": round(100 * statistics.fmean(r["recall"] for r in subset), 4),
                "all_evidence_pct": round(100 * statistics.fmean(r["all"] for r in subset), 4),
                "search_recall_at_5_pct": round(100 * statistics.fmean(r["search_r5"] for r in subset), 4),
                "search_recall_at_10_pct": round(100 * statistics.fmean(r["search_r10"] for r in subset), 4),
                "search_recall_at_k_pct": round(100 * statistics.fmean(r["search_rk"] for r in subset), 4),
                "mean_tokens": round(statistics.fmean(r["tokens"] for r in subset), 2),
                "mean_recent_tokens": round(statistics.fmean(r["recent_tokens"] for r in subset), 2),
                "mean_retrieved_tokens": round(statistics.fmean(r["retrieved_tokens"] for r in subset), 2),
                "changed_vs_legacy": sum(r["changed_vs_legacy"] for r in subset),
                "boosted_questions": sum(r["boosted"] for r in subset),
                "search_p50_ms": round(statistics.median(r["search_ms"] for r in subset), 3),
                "build_p50_ms": p50, "build_p95_ms": p95,
                "overruns": sum(r["tokens"] > budget for r in subset),
            })
    return result


def digest(path):
    """Hash a file in bounded memory (the LME dataset is hundreds of MB)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, obj):
    """Replace a complete JSON checkpoint, never expose a half-written file."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def checkpoint_directory(args, data_path, count):
    """Refuse to resume if the input, evaluation code or configuration differs."""
    if args.checkpoint is None:
        return None
    directory = args.checkpoint
    directory.mkdir(parents=True, exist_ok=True)
    sources = sorted((ROOT / "nomem").rglob("*.py")) + [
        Path(__file__).resolve(), Path(loc.__file__), Path(lme.__file__),
        ROOT / "benchmarks/locomo_text.py",
    ]
    model = None
    if args.model:
        model_dir = Path(args.model)
        model = {name: digest(model_dir / name)
                 for name in ("config.json", "tokenizer.json", "model.safetensors")}
    manifest = {
        "dataset": args.dataset, "dataset_sha256": digest(data_path),
        "groups": count, "limit": args.limit if args.dataset == "longmemeval" else None,
        "budgets": list(BUDGETS), "policies": {k: list(v) for k, v in POLICIES.items()},
        "model_sha256": model, "workers": args.workers,
        "python": platform.python_version(),
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in sources},
    }
    path = directory / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"checkpoint configuration differs: {directory}")
    else:
        if any(directory.iterdir()):
            raise ValueError(f"nonempty checkpoint directory without manifest: {directory}")
        atomic_json(path, manifest)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Optional local Model2Vec model directory")
    parser.add_argument("--dataset", choices=["locomo", "longmemeval"], required=True)
    parser.add_argument("--limit", type=int, default=0, help="LongMemEval answerable sample size (0 = full set)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        help="Optional directory for restart-safe per-group results")
    args = parser.parse_args()
    if args.dataset == "locomo":
        data_path = loc.DEFAULT_DATA
        data = json.loads(data_path.read_text())
        task = locomo_task
    else:
        data_path = lme.DEFAULT_DATA
        data = lme.select(json.loads(data_path.read_text()), args.limit)
        task = lme_task
    checkpoint = checkpoint_directory(args, data_path, len(data))
    rows = []
    remaining = {}
    for index, item in enumerate(data):
        path = checkpoint / f"group-{index:04d}.json" if checkpoint else None
        if path is not None and path.exists():
            rows.extend(json.loads(path.read_text()))
        else:
            remaining[index] = item
    resumed = len(data) - len(remaining)
    print(f"{args.dataset}: {resumed}/{len(data)} groups already checkpointed", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(task, i, item, args.model): i for i, item in remaining.items()}
        for completed, future in enumerate(as_completed(futures), resumed + 1):
            result = future.result()
            if checkpoint is not None:
                atomic_json(checkpoint / f"group-{futures[future]:04d}.json", result)
            rows.extend(result)
            if completed % (1 if args.dataset == "locomo" else 10) == 0 or completed == len(data):
                print(f"{args.dataset}: {completed}/{len(data)} ({time.perf_counter() - start:.1f}s)", flush=True)
    atomic_json(args.out, {
        "dataset": args.dataset, "embedder": "model2vec" if args.model else "none",
        "workers": args.workers, "wall_seconds": round(time.perf_counter() - start, 2),
        "resumed_groups": resumed,
        "results": summarize(rows),
    })
    print(args.out.read_text())


if __name__ == "__main__":
    main()
