"""Free native-context experiment: gated chronological evidence diversification.

Run from any cwd. No gold fields are read by the retrieval policy.
"""
from __future__ import annotations
import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from nomem import ApproxCounter, NoMem
from locomo_bench import ingest, CATEGORIES

# Explicit enumeration/comparison requests, not a benchmark category switch.
LIST = re.compile(r"\b(?:both|each|all|different|various|multiple|several|how many|how often|list|in common|compare|types? of|kinds? of)\b", re.I)
PLURAL = re.compile(r"\b(?:what|which)\s+(?:[\w'-]+\s+){0,2}([\w'-]+s)\b", re.I)
EXCLUDE = {"is", "was", "has", "does", "his", "this", "its", "yes"}

def multi_intent(query):
    return bool(LIST.search(query) or any(
        m.group(1).lower() not in EXCLUDE for m in PLURAL.finditer(query)
    ))

def spread(hits, k):
    """Greedily discount repeat hits from the same session/day.
    The first hit is unchanged; no additional score or text information.
    """
    remaining = list(hits)
    result = []
    counts = Counter()
    def group(hit):
        m = hit.message
        return (m.session_id, int(m.created_at // 86400))
    while remaining and len(result) < k:
        idx = max(range(len(remaining)), key=lambda i:
                  remaining[i].score / (1 + counts[group(remaining[i])]) ** 0.5)
        hit = remaining.pop(idx)
        result.append(hit)
        counts[group(hit)] += 1
    return result

def worker(args):
    ci, sample, budgets = args
    mem = NoMem(max_tokens=1000, counter=ApproxCounter(), retrieval_top_k="auto",
                session_id=f"conv{ci}")
    by_dia, _ = ingest(mem, sample["conversation"])
    original = mem.retriever.search
    rows = []
    for qi, qa in enumerate(sample["qa"]):
        cat = qa.get("category")
        if cat not in CATEGORIES:
            continue
        ev = {by_dia[e].id: by_dia[e] for e in qa.get("evidence", []) if e in by_dia}
        if not ev:
            continue
        query = qa["question"]
        gated = multi_intent(query)
        for budget in budgets:
            mem.max_tokens = budget
            for mode in ("base", "wide", "spread"):
                found = []
                def search(q, k, now, session):
                    # widen only for eligible questions; spread reorders the same
                    # candidate list as wide, then truncates to original K.
                    depth = max(k, 100) if mode != "base" and gated else k
                    hits = original(q, depth, now, session)
                    if mode == "spread" and gated:
                        hits = spread(hits, k)
                    else:
                        hits = hits[:k]
                    found.extend(h.message.id for h in hits)
                    return hits
                mem.retriever.search = search
                t0 = time.perf_counter()
                ctx = mem.build_context(query)
                dt = time.perf_counter() - t0
                assert ctx.tokens_used <= budget
                recovered = sum(m.content in ctx.text or m.dated_content in ctx.text for m in ev.values())
                rows.append(dict(conv=ci, qi=qi, cat=CATEGORIES[cat], gated=gated,
                                 budget=budget, mode=mode, recall=recovered/len(ev),
                                 all=recovered==len(ev), candidate=len(set(found)&ev.keys())/len(ev),
                                 tokens=ctx.tokens_used, ms=dt*1000))
    mem.close()
    return rows

def summarize(rows):
    out = {}
    for budget in sorted({r["budget"] for r in rows}):
        out[str(budget)] = {}
        for mode in ("base", "wide", "spread"):
            sel = [r for r in rows if r["budget"]==budget and r["mode"]==mode]
            by = {}
            for group in ("all", "gated", *CATEGORIES.values()):
                subset = [r for r in sel if group=="all" or (group=="gated" and r["gated"]) or r["cat"]==group]
                if not subset:
                    continue
                by[group] = dict(n=len(subset), recall=round(100*statistics.mean(r["recall"] for r in subset),3),
                                 all=round(100*statistics.mean(r["all"] for r in subset),3),
                                 candidate=round(100*statistics.mean(r["candidate"] for r in subset),3),
                                 tokens=round(statistics.mean(r["tokens"] for r in subset),2),
                                 p50_ms=round(statistics.median(r["ms"] for r in subset),3))
            out[str(budget)][mode] = by
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=int, nargs="+", default=[1000,4000])
    args = ap.parse_args()
    data = json.loads(args.data.read_text())
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for group in ex.map(worker, [(i, s, args.budget) for i,s in enumerate(data)]):
            rows.extend(group)
            print("finished conversation",group[0]["conv"],flush=True)
    summary = summarize(rows)
    args.out.write_text(json.dumps({"summary":summary,"rows":rows},indent=2))
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
