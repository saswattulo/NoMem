"""Small, single-process un-memoized native context latency spot check."""
import argparse,json,random,statistics,time
from pathlib import Path
from matrix import ROOT,Plan,BridgeIndex
from nomem import NoMem,ApproxCounter,RetrievalConfig
from nomem.embed import Model2VecEmbedder
from qa_bench import _turns,_questions,CATEGORIES
from locomo_text import turn_caption
from longmemeval_bench import _clock
from run_matrix import FIXED_NOW
MODES=["baseline","deep_pool400","temporal_pack","adaptive2_4k"]
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--audit",required=True)
    p.add_argument("--model",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    data=json.load(open(a.data));audit={x["question_id"]:x for x in json.load(open(a.audit))}
    model=Model2VecEmbedder(a.model);rows=[]
    for ci in (0,7):
        s=data[ci];mem=NoMem.deep_retrieval(counter=ApproxCounter(),embedder=model,session_id=f"lat{ci}")
        ms=[];dia={}
        for _,ts,i,t in _turns(s["conversation"]):
            m=mem.add("user",f"{t['speaker']}: {t['text']}",timestamp=ts+i*30,caption=turn_caption(t));ms.append(m);dia[t["dia_id"]]=m.id
        index=BridgeIndex(ms);last=max(m.created_at for m in ms)
        eligible=[]
        for qi,qa in _questions(s):
            au=audit.get(f"locomo_{ci}_qa{qi}",{});gold={dia[d.strip()] for d in (au.get("correct_evidence") or qa.get("evidence",[])) if d.strip() in dia}
            if au.get("error_type")!="WRONG_GOLD" and gold:eligible.append((qi,qa,gold))
        rng=random.Random(20261231+ci)
        # 2 multi-hop, 2 temporal, 1 single-hop, 1 open-domain per group.
        selected=[]
        for cat,n in [(1,2),(2,2),(4,1),(3,1)]:
            cand=[x for x in eligible if x[1]["category"]==cat];selected+=rng.sample(cand,min(n,len(cand)))
        for qi,qa,gold in selected:
            mode_order=MODES[qi%len(MODES):]+MODES[:qi%len(MODES)]
            with _clock(FIXED_NOW):
                for mode in mode_order:
                    q=qa["question"]
                    native=mem.retriever.search;order=mem._packing_order;oldpool=mem.retriever.config.pool;oldbudget=mem.max_tokens
                    t=time.perf_counter()
                    try:
                        if mode=="deep_pool400":mem.retriever.config.pool=400
                        elif mode in ("temporal_pack","adaptive2_4k"):
                            plan=Plan(mem,index,ms,q,FIXED_NOW,last,gold,f"{ci}-{qi}")
                            hits,pack,budget,_,_,_,_,_=plan.get(mode)
                            mem.retriever.search=lambda q,k,now,session:hits[:k]
                            if pack is not None:
                                mem._packing_order=lambda h,log:[x.message for x in pack]
                            mem.max_tokens=budget
                        ctx=mem.build_context(query=q)
                        elapsed=(time.perf_counter()-t)*1000
                    finally:
                        mem.retriever.search=native;mem._packing_order=order;mem.retriever.config.pool=oldpool;mem.max_tokens=oldbudget
                    packed={l.ref for l in ctx.log if l.action in ("retrieved","added") and isinstance(l.ref,int)}
                    assert ctx.tokens_used<=ctx.max_tokens
                    rows.append(dict(qid=f"{ci}-{qi}",category=CATEGORIES[qa["category"]],mode=mode,context_ms=round(elapsed,3),tokens=ctx.tokens_used,gold_n=len(gold),pack_n=len(gold&packed)))
            Path(a.out).write_text(json.dumps(rows,indent=2)+"\n")
            print("complete",ci,qi,flush=True)
        mem.close()
    for m in MODES:
        xs=sorted(r["context_ms"] for r in rows if r["mode"]==m)
        print(m,len(xs),"p50",statistics.median(xs),"p95",xs[round(.95*(len(xs)-1))],flush=True)
if __name__=="__main__":main()
