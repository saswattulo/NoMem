"""Run native baseline vs optional profile on authored synthetic corpora."""
import argparse, json, math, random, statistics, time, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
from pathlib import Path
from nomem import NoMem, RetrievalConfig, ScriptCounter, Model2VecEmbedder, HashingEmbedder
from fixtures import DOMAINS, LANG, CONCEPTS, fact, query
from profiles import Concepts, Sidecar
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"2026-12-31-retrieval-matrix"))
from fast_context import memoized_lines

SEED=20261231
BUDGETS=(512, 1000, 4000)
ARMS=("rules","hash","potion","profile_fusion","profile_strict")

def cases_domain(domain):
    prefix,schema=DOMAINS[domain]
    profile=Concepts({c:v[3] for c,v in schema.items()})
    records=[]; queries=[]
    for i in range(12):
        entity=f"{prefix}{i:03d}"
        for j,(c,(field,known,novel,_)) in enumerate(schema.items()):
            key=f"{entity}-{c}"
            records.append((key,fact(entity,field,100*i+j)))
            # same entity, non-evidence notes include terms in ambiguous ways.
            if i<5:
                queries += [(query(entity,field),key,"literal"),(query(entity,known),key,"profile_alias"),(query(entity,novel),key,"unseen")]
    return profile,records,queries

def cases_language(record_lang):
    profile=Concepts({c:[term for locale in LANG.values() for term in locale[j][:2]] for j,c in enumerate(CONCEPTS)})
    records=[];queries=[]
    for i in range(12):
        entity=f"R{i:03d}"
        for j,c in enumerate(CONCEPTS):
            key=f"{entity}-{c}"
            records.append((key,fact(entity,LANG[record_lang][j][0],100*i+j)))
            if i<3:
                for variant,q_lang,style in [("literal",record_lang,0),("profile_alias",record_lang,1),("unseen",record_lang,2),("cross_known","en" if record_lang!="en" else "hi",1),("cross_unseen","en" if record_lang!="en" else "hi",2)]:
                    queries.append((query(entity,LANG[q_lang][j][style]),key,variant))
    return profile,records,queries

def eval_corpus(group, kind, profile, records, queries, model):
    results=[]; audits=[]; parity=[]
    for backend in ("rules","hash","potion"):
        embed={"rules":None,"hash":HashingEmbedder,"potion":model}[backend]
        if backend=="hash": embed=embed()
        mem=NoMem.deep_retrieval(counter=ScriptCounter(),user_id="target",session_id="archive",
                    retrieval=RetrievalConfig(pool=200),embedder=embed,facts_ratio=0)
        shuffled=records[:]
        random.Random(SEED).shuffle(shuffled)
        target={};messages=[]
        for n,(key,text) in enumerate(shuffled):
            msg=mem.add("user",text,timestamp=1704067200+n*60)
            target[key]=msg.id
            messages.append(msg)
        # Current session is separate; no recent transcript shortcut. Other user
        # has same identifiers, never visible even with cross-session retrieval.
        other=NoMem(user_id="other",session_id="archive",db=mem.store,counter=ScriptCounter(),embedder=embed)
        alien=other.add("user",shuffled[0][1]+" PRIVATE-OTHER-USER",timestamp=1804067200)
        reader=NoMem.deep_retrieval(counter=ScriptCounter(),user_id="target",session_id="active",
                  db=mem.store,scope="user",retrieval=RetrievalConfig(pool=200),embedder=embed,facts_ratio=0)
        start=time.perf_counter();sidecar=Sidecar(profile,messages)
        build_ms=(time.perf_counter()-start)*1000
        native=reader.search_hits
        arms=(backend,) if backend!="potion" else (backend,"profile_fusion","profile_strict")
        def hits(q,k=None,*,scope=None):
            k=5 if k is None else k
            session=reader.session_id if scope=="session" else None
            if arm=="profile_strict":
                found=sidecar.candidates(q,session)
                if found:
                    from nomem.retrieval import Hit
                    return [Hit(m,1.0,["profile-concept"]) for m in found][:k]
            base=native(q,k,scope=scope)
            return sidecar.rank(q,base,k,session,"fusion") if arm=="profile_fusion" else base
        for ix,(q,key,variant) in enumerate(queries):
            gold=target[key]
            for arm in arms[ix%len(arms):]+arms[:ix%len(arms)]:
                reader.search_hits=hits
                t=time.perf_counter();ranked=hits(q,20);search_ms=(time.perf_counter()-t)*1000
                ids=[h.message.id for h in ranked]
                rank=ids.index(gold)+1 if gold in ids else None
                for budget in BUDGETS:
                    reader.max_tokens=budget
                    t=time.perf_counter()
                    with memoized_lines(reader):
                        ctx=reader.build_context(q)
                    context_ms=(time.perf_counter()-t)*1000
                    if ix==0:
                        native_ctx=reader.build_context(q)
                        parity.append((native_ctx.text,native_ctx.messages,native_ctx.tokens_used,native_ctx.log)==(ctx.text,ctx.messages,ctx.tokens_used,ctx.log))
                    shown={l.ref for l in ctx.log if l.action in ("retrieved","added") and isinstance(l.ref,int)}
                    results.append(dict(kind=kind,group=group,case=ix,variant=variant,arm=arm,budget=budget,rank=rank,
                        recall=gold in shown,context_ms=context_ms,search_ms=search_ms,tokens=ctx.tokens_used,
                        budget_ok=ctx.tokens_used<=budget,foreign=alien.id in ids or "PRIVATE-OTHER-USER" in ctx.text,
                        profile_match=bool(sidecar.candidates(q,None))))
        reader.search_hits=native
        audits.append(dict(group=group,backend=backend,sidecar_build_ms=build_ms,records=len(messages),
                           scope_control=not sidecar.candidates(queries[0][0],"active")))
        # Reader and other do not own store; close store once.
        mem.close()
    return results,audits,parity

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        for key in ((r["kind"],"all",r["variant"],r["arm"],r["budget"]),
                    (r["kind"],r["group"],r["variant"],r["arm"],r["budget"])):
            groups[key].append(r)
    out=[]
    for (kind,group,variant,arm,budget),rr in sorted(groups.items()):
        n=len(rr)
        p95=lambda f:sorted(f(r) for r in rr)[math.ceil(.95*n)-1]
        out.append(dict(kind=kind,group=group,variant=variant,arm=arm,budget=budget,n=n,
            r1=sum(r["rank"]==1 for r in rr)/n,r5=sum(r["rank"] is not None and r["rank"]<=5 for r in rr)/n,
            context_recall=sum(r["recall"] for r in rr)/n,mean_tokens=statistics.mean(r["tokens"] for r in rr),
            search_p95_ms=p95(lambda r:r["search_ms"]),context_p95_ms=p95(lambda r:r["context_ms"]),
            overruns=sum(not r["budget_ok"] for r in rr),foreign=sum(r["foreign"] for r in rr)))
    return out

MODEL=None
def init_worker(model_path):
    global MODEL
    MODEL=Model2VecEmbedder(model_path)
def task(args):
    kind,group,quick=args
    fn=cases_domain if kind=="domain" else cases_language
    profile,records,queries=fn(group)
    if quick:queries=queries[:3]
    return group,eval_corpus(group,kind,profile,records,queries,MODEL)

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--out",required=True)
    p.add_argument("--quick",action="store_true");p.add_argument("--workers",type=int,default=1);a=p.parse_args()
    rows=[];audits=[];parity=[]
    jobs=[(kind,group,a.quick) for kind,groups in (("domain",DOMAINS),("language",LANG)) for j,group in enumerate(groups) if not a.quick or j==0]
    if a.workers==1:
        init_worker(a.model)
        for job in jobs:
            group,(r,au,pa)=task(job); rows+=r;audits+=au;parity+=pa
            print(group,len(r),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers,initializer=init_worker,initargs=(a.model,)) as ex:
            for f in as_completed([ex.submit(task,job) for job in jobs]):
                group,(r,au,pa)=f.result();rows+=r;audits+=au;parity+=pa
                print(group,len(r),flush=True)
    rows.sort(key=lambda r:(r["kind"],r["group"],r["case"],r["arm"],r["budget"]))
    result=dict(rows=rows,summary=summarize(rows),audit=audits,parity=dict(passed=sum(parity),n=len(parity)),workers=a.workers,context_timing="memoized render lines; concurrent if workers>1")
    Path(a.out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("native context parity",sum(parity),"/",len(parity),flush=True)
    print("rows",len(rows),"overruns",sum(not r["budget_ok"] for r in rows),"foreign",sum(r["foreign"] for r in rows))
if __name__=="__main__":main()
