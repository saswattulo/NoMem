"""Cross-dataset validation of the gated deeper candidate profile, at 4k."""
import argparse, json, statistics, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiment import multi_intent
from residual import LocalPotion, Model2VecEmbedder
from nomem import NoMem, ApproxCounter
from longmemeval_bench import ingest, _clock, _parse_date, select

def worker(args):
    qi,item,model,local=args
    enc=LocalPotion(model) if local else Model2VecEmbedder(str(model))
    mem=NoMem(max_tokens=4000,counter=ApproxCounter(),retrieval_top_k="auto",
              packing_strategy="cost",embedder=enc,session_id=item["question_id"])
    _,evidence,_=ingest(mem,item)
    ev={m.id:m for m in evidence}
    if not ev: return []
    q=item["question"];gated=multi_intent(q); rows=[]
    original=mem.retriever.search
    for mode in ("base","deep"):
        found=[]
        def search(query,k,now,session):
            hits=original(query,k,now,session)
            found.extend(h.message.id for h in hits);return hits
        mem.retriever.search=search
        deep=mode=="deep" and gated
        mem.retrieval_top_k=200 if deep else "auto"
        mem.retriever.config.pool=200 if deep else 100
        with _clock(_parse_date(item["question_date"])):
            t0=time.perf_counter();ctx=mem.build_context(q);dt=time.perf_counter()-t0
        assert ctx.tokens_used<=4000
        n=sum(m.content in ctx.text or m.dated_content in ctx.text for m in ev.values())
        rows.append(dict(qi=qi,cat=item["question_type"],gated=gated,mode=mode,
                         recall=n/len(ev),all=n==len(ev),candidate=len(set(found)&ev.keys())/len(ev),
                         tokens=ctx.tokens_used,ms=dt*1000))
    mem.close();return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True);ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--local",action="store_true");ap.add_argument("--limit",type=int,default=100)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--workers",type=int,default=5)
    args=ap.parse_args();items=select(json.loads(args.data.read_text()),args.limit)
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for chunk in ex.map(worker,[(i,item,args.model,args.local) for i,item in enumerate(items)]):
            rows.extend(chunk)
            if len(rows)%20==0:print(len(rows),flush=True)
    summary={}
    for mode in ("base","deep"):
        summary[mode]={}
        for g in ["all","gated",*sorted({r["cat"] for r in rows})]:
            sub=[r for r in rows if r["mode"]==mode and (g=="all" or g=="gated" and r["gated"] or g==r["cat"])]
            if sub:summary[mode][g]=dict(n=len(sub),recall=100*statistics.mean(r["recall"] for r in sub),
                all=100*statistics.mean(r["all"] for r in sub),candidate=100*statistics.mean(r["candidate"] for r in sub),
                p50_ms=statistics.median(r["ms"] for r in sub))
    args.out.write_text(json.dumps(dict(local=args.local,summary=summary,rows=rows),indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
