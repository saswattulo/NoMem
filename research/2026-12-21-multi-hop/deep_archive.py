"""Selective and unconditional deeper candidate search, adaptive archival allocation."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from experiment import multi_intent
from nomem import NoMem, ApproxCounter, Model2VecEmbedder
from locomo_bench import ingest, CATEGORIES

from residual import LocalPotion

def worker(args):
    ci,sample,budgets,model,local=args
    enc=None if model is None else LocalPotion(model) if local else Model2VecEmbedder(str(model))
    mem=NoMem(max_tokens=1000,counter=ApproxCounter(),retrieval_top_k="auto",
              session_id=f"conv{ci}",embedder=enc,archival_ratio="auto")
    by_dia,_=ingest(mem,sample["conversation"])
    original=mem.retriever.search
    rows=[]
    for qi,qa in enumerate(sample["qa"]):
        cat=qa.get("category")
        if cat not in CATEGORIES:continue
        ev={by_dia[e].id:by_dia[e] for e in qa.get("evidence",[]) if e in by_dia}
        if not ev:continue
        query=qa["question"]; gated=multi_intent(query)
        for budget in budgets:
            mem.max_tokens=budget
            for mode in ("base","deep","deep_all"):
                found=[]
                def search(q,k,now,session):
                    hits=original(q,k,now,session)
                    found.extend(h.message.id for h in hits)
                    return hits
                mem.retriever.search=search
                deep=mode=="deep_all" or mode=="deep" and gated
                mem.retrieval_top_k=200 if deep else "auto"
                mem.retriever.config.pool=200 if deep else 100
                t0=time.perf_counter();ctx=mem.build_context(query);dt=time.perf_counter()-t0
                assert ctx.tokens_used<=budget
                n=sum(m.content in ctx.text or m.dated_content in ctx.text for m in ev.values())
                rows.append(dict(conv=ci,qi=qi,cat=CATEGORIES[cat],gated=gated,budget=budget,mode=mode,
                    recall=n/len(ev),all=n==len(ev),candidate=len(set(found)&ev.keys())/len(ev),
                    tokens=ctx.tokens_used,ms=dt*1000))
    mem.close();return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--model",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--local",action="store_true")
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--budget",nargs="+",type=int,default=[1000,4000])
    args=ap.parse_args()
    data=json.loads(args.data.read_text());rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for group in ex.map(worker,[(i,s,args.budget,args.model,args.local) for i,s in enumerate(data)]):
            rows.extend(group);print("finished conversation",group[0]["conv"],flush=True)
    # summarize() enumerates specific modes from the first experiment, so
    # here derive the same metrics directly for each arm.
    import statistics
    summary={}
    for budget in args.budget:
        summary[str(budget)]={}
        for mode in ("base","deep","deep_all"):
            sel=[r for r in rows if r["budget"]==budget and r["mode"]==mode]
            summary[str(budget)][mode]={}
            for g in ["all","gated",*CATEGORIES.values()]:
                sub=[r for r in sel if g=="all" or g=="gated" and r["gated"] or r["cat"]==g]
                summary[str(budget)][mode][g]=dict(n=len(sub),recall=100*statistics.mean(r["recall"] for r in sub),
                    all=100*statistics.mean(r["all"] for r in sub),candidate=100*statistics.mean(r["candidate"] for r in sub),
                    p50_ms=statistics.median(r["ms"] for r in sub))
    args.out.write_text(json.dumps(dict(local=args.local,summary=summary,rows=rows),indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
