"""NoMem offline packing and context allocation ablations; no generation."""
import argparse, concurrent.futures as cf, json, os, re, sys, time, math
from pathlib import Path
from datetime import datetime
import numpy as np
import locomo_bench as loc
import longmemeval_bench as lme
from nomem import ApproxCounter, NoMem
from nomem.embed import Model2VecEmbedder

BUDGETS=(500,1000,2000,4000,8000)
BUILD_BUDGETS=(1000,4000)
BUILDS=(('default',30,.3,.9),('deep',100,.3,.9),('archive90',30,.9,.9),('deep_archive90',100,.9,.9),('deep_archive100',100,1.,1.))
PACKS=('rank','mmr','cost','coverage')
STOP=set('a an the and or to of for in on at by is are was were do does did what which how when where who why that this it i you he she they we me my your their his her have has had be been being with from as about can could would should will not so if then than them us our'.split())
COMPLEX=re.compile(r'\b(both|compare|difference|differences|similar|before|after|between|during|since|previous|over time|how many|how often|how long|list|all|multiple|several|across|various|and|earlier|later)\b',re.I)
def words(s):
    return set(re.findall(r"[a-z0-9]+",s.lower()))-STOP
_EMB=None
def model(path):
    global _EMB
    if _EMB is None: _EMB=Model2VecEmbedder(path)
    return _EMB
def score(found,n,cost,elapsed=0,retrieved=None,recent=None):
    return dict(recall=found/n,all=float(found==n),any=float(found>0),tokens=int(cost),ms=round(elapsed*1000,3),retrieved=retrieved,recent=recent)
def pack_features(hits,q,dataset,counter):
    texts=[h.message.dated_content for h in hits]
    keys=[h.message.id for h in hits]
    if dataset=='locomo':
        lines=[f"[{datetime.fromtimestamp(h.message.created_at).strftime('%-d %B %Y, %-I:%M %p')}] {t}" for h,t in zip(hits,texts)]
    else:
        lines=[f"[{datetime.fromtimestamp(h.message.created_at).strftime('%Y/%m/%d (%a) %H:%M')}] {h.message.role}: {t}" for h,t in zip(hits,texts)]
    costs=np.array([counter.count(l)+1 for l in lines],dtype=np.int32)
    rel=np.array([h.score for h in hits],dtype=float)
    rel=rel/max(float(rel.max()) if len(rel) else 0,1e-9)
    bags=[words(t) for t in texts]
    # Jaccard lexical overlap, not gold evidence or reference answers.
    sim=np.zeros((len(hits),len(hits)),dtype=np.float32)
    for i,a in enumerate(bags):
        for j in range(i):
            b=bags[j]; inter=len(a&b)
            sim[i,j]=sim[j,i]=inter/(len(a)+len(b)-inter) if a or b else 0
    qw=words(q)
    # weighted query-term coverage (rarer pool terms count more)
    terms=sorted(qw)
    cov=np.array([[int(w in a) for w in terms] for a in bags],dtype=np.float32).reshape(len(bags),len(terms))
    weights=1/np.sqrt(1+cov.sum(axis=0))
    if weights.size: weights/=weights.sum()
    return keys,costs,rel,sim,cov,weights
def pack(f,budget,kind,limit=None):
    keys,costs,rel,sim,cov,weights=f
    n=len(keys) if limit is None else min(len(keys),limit)
    used=0; picked=[]
    if kind=='rank':
        for i,c in enumerate(costs[:n]):
            if used+c<=budget: picked.append(i); used+=int(c)
        return {keys[i] for i in picked},used
    avail=np.ones(n,dtype=bool); maxsim=np.zeros(n); uncovered=weights.copy()
    # relevance is scaled by max fusion score; constants fixed before evaluation
    while True:
        feasible=avail & (costs[:n]<=budget-used)
        if not feasible.any(): break
        if kind=='mmr': utility=rel[:n]-.25*maxsim
        elif kind=='cost': utility=rel[:n]/np.maximum(costs[:n]/50,0.2)**.25
        elif kind=='coverage':
            novelty=(cov[:n]*uncovered).sum(axis=1)
            utility=(rel[:n]+.2*novelty-.15*maxsim)/np.maximum(costs[:n]/50,.2)**.15
        else: raise ValueError(kind)
        i=int(np.argmax(np.where(feasible,utility,-np.inf)))
        picked.append(i); avail[i]=False; used+=int(costs[i])
        maxsim=np.maximum(maxsim,sim[:n,i]); uncovered*=1-cov[i]
    return {keys[i] for i in picked},used
def run_question(mem,q,ev,dataset,qid,group,cat):
    ev_ids={m.id for m in ev}; n=len(ev_ids)
    real=mem.search_hits
    t=time.perf_counter()
    h100=real(q,100)
    search100=time.perf_counter()-t
    t=time.perf_counter()
    h30=real(q,30)
    search30=time.perf_counter()-t
    cache={30:h30,100:h100}
    mem.search_hits=lambda query,k=None,scope=None: cache[k] if query==q and k in cache else real(query,k,scope=scope)
    row=dict(dataset=dataset,qid=qid,group=group,category=cat,question=q,evidence=n,search={},build={},pack={},complex=bool(COMPLEX.search(q)),query_words=len(words(q)))
    for depth in (5,10,20,30,50,100):
        hits=h30 if depth==30 else h100[:depth]
        row['search'][str(depth)]=len(ev_ids&{h.message.id for h in hits})/n
    row['search_ms']={'30':search30*1000,'100':search100*1000}
    row['margin']=(h100[0].score-h100[1].score)/max(h100[0].score,1e-9) if len(h100)>1 else 1
    for b in BUILD_BUDGETS:
        for name,k,r,m in BUILDS:
            mem.max_tokens=b; mem.retrieval_top_k=k; mem.archival_ratio=r; mem.archival_max_ratio=m
            t=time.perf_counter(); res=mem.build_context(query=q); elapsed=time.perf_counter()-t
            assert res.tokens_used<=b,(qid,name,b,res.tokens_used)
            # Match the repo's evidence-text metric for native contexts.
            found=sum(1 for msg in {m.id:m for m in ev}.values() if msg.content in res.text or msg.dated_content in res.text)
            u=res.usage()
            row['build'][f'{name}:{b}']=score(found,n,res.tokens_used,elapsed,u['retrieved'],u['recent'])
    mem.search_hits=real
    t=time.perf_counter(); f=pack_features(h100,q,dataset,mem.counter); row['features_ms']=(time.perf_counter()-t)*1000
    f30=pack_features(h30,q,dataset,mem.counter)
    for b in BUDGETS:
        for kind in PACKS:
            t=time.perf_counter(); ids,u=pack(f,b,kind); elapsed=time.perf_counter()-t
            assert u<=b
            row['pack'][f'{kind}:{b}']=score(len(ids&ev_ids),n,u,elapsed)
        # separate depth ablation with EXACT top-30 search and same greedy packing
        t=time.perf_counter()
        ids,cost=pack(f30,b,'rank')
        row['pack'][f'rank30:{b}']=score(len(ids&ev_ids),n,cost,time.perf_counter()-t)
    return row
def loc_task(args):
    i,item,path=args
    mem=NoMem(max_tokens=8000,counter=ApproxCounter(),embedder=model(path),session_id=f'conv{i}')
    try:
        by_dia,_=loc.ingest(mem,item['conversation'])
        rows=[]
        for j,qa in enumerate(item['qa']):
            cat=qa.get('category')
            if cat not in loc.CATEGORIES: continue
            ev=[by_dia[x] for x in qa.get('evidence',[]) if x in by_dia]
            if ev: rows.append(run_question(mem,qa['question'],ev,'locomo',f'{i}:{j}',i,loc.CATEGORIES[cat]))
        return rows
    finally: mem.close()
def lme_task(args):
    i,item,path=args
    mem=NoMem(max_tokens=8000,counter=ApproxCounter(),embedder=model(path),session_id=item['question_id'])
    try:
        _,ev,_=lme.ingest(mem,item)
        if not ev:return []
        with lme._clock(lme._parse_date(item['question_date'])):
            return [run_question(mem,item['question'],ev,'longmemeval',item['question_id'],i,item['question_type'])]
    finally: mem.close()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--dataset',choices=['locomo','longmemeval'],required=True); ap.add_argument('--limit',type=int)
    ap.add_argument('--workers',type=int,default=8); ap.add_argument('--groups',type=int)
    args=ap.parse_args()
    if args.dataset=='locomo':
        data=json.loads(loc.DEFAULT_DATA.read_text()); task=loc_task
        if args.groups:data=data[:args.groups]
    else:
        data=lme.select(json.loads(lme.DEFAULT_DATA.read_text()),args.limit);task=lme_task
    t=time.perf_counter()
    with open(args.out,'w') as out,cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(task,(i,item,args.model)) for i,item in enumerate(data)]
        count=0
        for i,f in enumerate(cf.as_completed(futures)):
            rows=f.result()
            for row in rows: out.write(json.dumps(row)+'\n')
            out.flush();count+=len(rows)
            if args.dataset=='locomo' or (i+1)%10==0:
                print(f'{args.dataset} groups {i+1}/{len(data)} questions {count} time {time.perf_counter()-t:.1f}s',flush=True)
if __name__=='__main__':main()
