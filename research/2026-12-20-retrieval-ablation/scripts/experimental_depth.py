"""Candidate-depth/pool sweep: native assembly at 2k/4k and packed 8k/16k."""
import argparse, concurrent.futures as cf, json,time
from datetime import datetime
from experimental_ablation import loc,model,score
from nomem import ApproxCounter,NoMem
def run_task(args):
    idx,item,emb=args;counter=ApproxCounter()
    mem=NoMem(max_tokens=4000,counter=counter,embedder=model(emb),session_id=f'conv{idx}')
    try:
        by_dia,_=loc.ingest(mem,item['conversation'])
        rows=[]
        real=mem.search_hits;config=mem.retriever.config
        for j,qa in enumerate(item['qa']):
            if qa.get('category') not in loc.CATEGORIES:continue
            ev=[by_dia[e] for e in qa.get('evidence',[]) if e in by_dia]
            if not ev:continue
            gold={m.id for m in ev};n=len(gold);q=qa['question'];cache={};row=dict(qid=f'{idx}:{j}',group=idx,category=loc.CATEGORIES[qa['category']],results={},build={})
            for pool,k in [(100,30),(100,50),(100,75),(100,100),(100,200),(200,200)]:
                config.pool=pool
                t=time.perf_counter();hits=real(q,k);ms=1000*(time.perf_counter()-t)
                cache[pool,k]=hits
                costs=[counter.count(f"[{datetime.fromtimestamp(h.message.created_at).strftime('%-d %B %Y, %-I:%M %p')}] {h.message.dated_content}")+1 for h in hits]
                r={'search_recall':len(gold&{h.message.id for h in hits})/n,'search_ms':ms,'candidates':len(hits)}
                for b in [2000,4000,8000,16000]:
                    used=0;ids=set()
                    for h,c in zip(hits,costs):
                        if used+c<=b:used+=c;ids.add(h.message.id)
                    r[str(b)]=score(len(gold&ids),n,used)
                row['results'][f'{pool}:{k}']=r
            config.pool=100
            mem.search_hits=lambda query,k=None,scope=None:cache[(100,k)] if query==q and (100,k) in cache else real(query,k,scope=scope)
            for b in (2000,4000):
                for k in (30,50,75,100):
                    mem.max_tokens=b;mem.retrieval_top_k=k
                    t=time.perf_counter();res=mem.build_context(query=q);elapsed=time.perf_counter()-t
                    assert res.tokens_used<=b
                    found=sum(1 for m in {m.id:m for m in ev}.values() if m.content in res.text or m.dated_content in res.text)
                    usage=res.usage();row['build'][f'{k}:{b}']=score(found,n,res.tokens_used,elapsed,usage['retrieved'],usage['recent'])
            mem.search_hits=real
            rows.append(row)
        return rows
    finally:mem.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    data=json.loads(loc.DEFAULT_DATA.read_text());t=time.perf_counter()
    with open(a.out,'w') as f,cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        fs=[pool.submit(run_task,(i,v,a.model)) for i,v in enumerate(data)]
        for i,ft in enumerate(cf.as_completed(fs)):
            for row in ft.result():f.write(json.dumps(row)+'\n')
            f.flush();print('depth',i+1,'/',len(data),round(time.perf_counter()-t,1),'s',flush=True)
if __name__=='__main__':main()
