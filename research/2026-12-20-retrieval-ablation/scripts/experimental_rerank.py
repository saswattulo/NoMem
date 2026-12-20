"""Sampled cross-encoder depth and conditional reranking ablation."""
import argparse, concurrent.futures as cf, json,time
from pathlib import Path
from datetime import datetime
from experimental_ablation import loc,lme,model,COMPLEX
from nomem import ApproxCounter,NoMem
from nomem.rerank import CrossEncoderReranker
_R=None
DEPTHS=(0,10,20,50)
BUDGETS=(500,1000,2000,4000)
def reranker(path):
    global _R
    if _R is None: _R=CrossEncoderReranker(path,depth=50,threads=1)
    return _R
def run_task(args):
    idx,item,emb,ce,n=args
    counter=ApproxCounter()
    mem=NoMem(max_tokens=4000,counter=counter,embedder=model(emb),session_id=f'conv{idx}')
    try:
        by_dia,_=loc.ingest(mem,item['conversation'])
        qs=[(j,q,[by_dia[e] for e in q.get('evidence',[]) if e in by_dia]) for j,q in enumerate(item['qa']) if q.get('category') in loc.CATEGORIES]
        qs=[x for x in qs if x[2]]
        if n and n<len(qs): qs=[qs[int(i*len(qs)/n)] for i in range(n)]
        rows=[]
        rr=reranker(ce)
        # warmup, excluded from query latencies
        rr.scores("What is the topic?",["An example conversation."])
        for j,qa,ev in qs:
            q=qa['question'];gold={m.id for m in ev}
            t=time.perf_counter();hits=mem.search_hits(q,100); searchms=1000*(time.perf_counter()-t)
            costs={h.message.id:counter.count(f"[{datetime.fromtimestamp(h.message.created_at).strftime('%-d %B %Y, %-I:%M %p')}] {h.message.dated_content}")+1 for h in hits}
            row=dict(qid=f'{idx}:{j}',group=idx,category=loc.CATEGORIES[qa['category']],question=q,evidence=len(gold),results={},search_ms=searchms,complex=bool(COMPLEX.search(q)),margin=(hits[0].score-hits[1].score)/max(hits[0].score,1e-9) if len(hits)>1 else 1)
            for d in DEPTHS:
                t=time.perf_counter()
                if d: rr.depth=d; new=rr.rerank(q,hits)
                else:new=hits
                ms=1000*(time.perf_counter()-t)
                row['results'][str(d)]={'rerank_ms':ms,'r10':len(gold&{h.message.id for h in new[:10]})/len(gold),'r20':len(gold&{h.message.id for h in new[:20]})/len(gold)}
                for b in BUDGETS:
                    used=0;ids=set()
                    for h in new:
                        cost=costs[h.message.id]
                        if used+cost<=b:used+=cost;ids.add(h.message.id)
                    row['results'][str(d)][str(b)]=dict(recall=len(ids&gold)/len(gold),all=float(gold<=ids),tokens=used)
            rows.append(row)
        return rows
    finally: mem.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--reranker',required=True);p.add_argument('--out',required=True);p.add_argument('--per-group',type=int,default=10);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    data=json.loads(loc.DEFAULT_DATA.read_text());t=time.perf_counter()
    with open(a.out,'w') as f,cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs=[pool.submit(run_task,(i,v,a.model,a.reranker,a.per_group)) for i,v in enumerate(data)]
        for i,ft in enumerate(cf.as_completed(fs)):
            for row in ft.result():f.write(json.dumps(row)+'\n')
            f.flush();print('rerank',i+1,'/',len(data),round(time.perf_counter()-t,1),'s',flush=True)
if __name__=='__main__':main()
