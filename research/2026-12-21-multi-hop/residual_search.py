"""Second retrieval along the residual query vector (research-only)."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from experiment import multi_intent
from nomem import NoMem, ApproxCounter, Model2VecEmbedder
from locomo_bench import ingest, CATEGORIES

from residual import LocalPotion

def residual_search(query, hits, k, enc, cache, mem, session):
    """Search the original scoped vector index along a complementary direction."""
    from nomem.retrieval import Hit
    if not hits: return hits
    q, seed = np.asarray(enc.encode([query,hits[0].message.content]), dtype=np.float32)
    q /= max(1e-8,np.linalg.norm(q))
    seed /= max(1e-8,np.linalg.norm(seed))
    similarity = float(q@seed)
    if similarity < 0.15: return hits
    residual = q - 0.8*similarity*seed
    residual /= max(1e-8,np.linalg.norm(residual))
    index=enc.vector_index(mem.store,mem.user_id,session)
    if index is None:return hits
    second=index.search(residual,30,exact=True)
    if not second or second[0][1]<=0:return hits
    acc={h.message.id:h for h in hits}
    msgs=mem.store.get_messages([i for i,_ in second])
    for i, score in second:
        if i not in msgs or score<=0:continue
        # Only encourage secondary directional similarity when the message
        # also bears nontrivial original-query relevance.
        if i not in cache:
            cache[i]=enc.encode([msgs[i].content])[0]
        v=np.asarray(cache[i],dtype=np.float32)
        v/=max(1e-8,np.linalg.norm(v))
        original_similarity=float(q@v)
        if original_similarity<0.1:continue
        priority=hits[0].score*0.65*score/second[0][1]
        old=acc.get(i)
        if old is None or priority>old.score:
            acc[i]=Hit(msgs[i],priority,list(old.reasons if old else [])+["residual-vector"])
    return sorted(acc.values(),key=lambda h:(-h.score,-h.message.id))[:k]

def worker(args):
    ci,sample,budgets,model,local=args
    enc=LocalPotion(model) if local else Model2VecEmbedder(str(model))
    mem=NoMem(max_tokens=1000,counter=ApproxCounter(),retrieval_top_k="auto",
              session_id=f"conv{ci}",embedder=enc)
    by_dia,_=ingest(mem,sample["conversation"])
    original=mem.retriever.search
    cache={}
    rows=[]
    for qi,qa in enumerate(sample["qa"]):
        cat=qa.get("category")
        if cat not in CATEGORIES:continue
        ev={by_dia[e].id:by_dia[e] for e in qa.get("evidence",[]) if e in by_dia}
        if not ev:continue
        query=qa["question"]; gated=multi_intent(query)
        for budget in budgets:
            mem.max_tokens=budget
            for mode in ("base","residual_search"):
                found=[]
                def search(q,k,now,session):
                    hits=original(q,k,now,session)
                    if mode=="residual_search" and gated:
                        hits=residual_search(q,hits,k,enc,cache,mem,session)
                    found.extend(h.message.id for h in hits)
                    return hits
                mem.retriever.search=search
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
    ap.add_argument("--model",type=Path,required=True)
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
        for mode in ("base","residual_search"):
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
