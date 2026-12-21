"""Free native-context experiment: gated context-neighbor and bridge expansion.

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
from nomem import annotate as A
from nomem.retrieval import Hit
from locomo_bench import ingest, CATEGORIES

# Explicit enumeration/comparison requests, not a benchmark category switch.
LIST = re.compile(r"\b(?:both|each|all|different|various|multiple|several|how many|how often|list|in common|compare|types? of|kinds? of)\b", re.I)
PLURAL = re.compile(r"\b(?:what|which)\s+(?:[\w'-]+\s+){0,2}([\w'-]+s)\b", re.I)
EXCLUDE = {"is", "was", "has", "does", "his", "this", "its", "yes"}

def multi_intent(query):
    return bool(LIST.search(query) or any(
        m.group(1).lower() not in EXCLUDE for m in PLURAL.finditer(query)
    ))

def bridge_terms(query, hits):
    qterms = set(A.content_terms(query))
    seen = set()
    for hit in hits[:3]:
        for term in A.entities(hit.message.content) + A.keyphrases(hit.message.content):
            terms = set(A.content_terms(term))
            if not terms or terms & qterms or term in seen or len(term) > 60:
                continue
            # Single generic words are a noisy bridge; keep entities or phrases.
            if len(terms) < 2 and term not in A.entities(hit.message.content):
                continue
            seen.add(term)
            yield term, hit.score
            break

def bridge(query, hits, k, search, now, session):
    acc = {h.message.id: h for h in hits}
    for term, score in bridge_terms(query, hits):
        expanded = search(term, 8, now, session)
        for rank, hit in enumerate(expanded):
            # Guard against FTS OR matches to only one phrase word.
            if not set(A.content_terms(term)) <= set(A.content_terms(hit.message.content)):
                continue
            priority = score * 0.55 / (rank + 1)**0.5
            old = acc.get(hit.message.id)
            if old is None or priority > old.score:
                acc[hit.message.id] = Hit(hit.message, priority,
                    list(old.reasons if old else hit.reasons) + ["bridge"])
    return sorted(acc.values(), key=lambda h: (-h.score, -h.message.id))[:k]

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
            for mode in ("base", "neighbors", "bridge"):
                found = []
                def search(q, k, now, session):
                    # widen only for eligible questions; spread reorders the same
                    # candidate list as wide, then truncates to original K.
                    depth = max(k, 100) if mode == "bridge" and gated else k
                    config = mem.retriever.config
                    span, seeds = config.context_span, config.context_seeds
                    try:
                        if mode == "neighbors" and gated:
                            config.context_span, config.context_seeds = 3, 12
                        hits = original(q, depth, now, session)
                    finally:
                        config.context_span, config.context_seeds = span, seeds
                    if mode == "bridge" and gated:
                        hits = bridge(q, hits, k, original, now, session)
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
        for mode in ("base", "neighbors", "bridge"):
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
