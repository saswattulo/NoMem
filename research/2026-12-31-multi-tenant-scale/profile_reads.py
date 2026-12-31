import argparse, concurrent.futures, json, re, statistics, time
from pathlib import Path
from nomem import NoMem, SQLiteStore, ApproxCounter

TOPICS=("travel planning","inventory forecast","software testing","customer support",
        "bike maintenance","project review","river photography","book recommendation")
MARK = re.compile(r"tenantmarkzz(\d{4,})")

def stats(xs):
    a=sorted(xs)
    return dict(n=len(a),p50_ms=round(statistics.median(a),3),
                p95_ms=round(a[int((len(a)-1)*.95)],3),
                max_ms=round(a[-1],3))

def timed(fn):
    t=time.perf_counter()
    y=fn()
    return (time.perf_counter()-t)*1000,y

def main():
    p=argparse.ArgumentParser();p.add_argument("--db",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    store=SQLiteStore(a.db);c=ApproxCounter()
    tenants=[0,1,391,999]
    metrics={}
    for u in tenants:
        user=f"u{u:04d}";cohort="deep" if u==0 else "light"
        for scope in ("user","session"):
            sid=None if scope=="user" else "s00000"
            m=NoMem(db=store,user_id=user,session_id="s00000",scope=scope,counter=c,max_tokens=1000,strict_budget=True)
            for q in TOPICS[:4]:
                vals=metrics.setdefault(f"{cohort}_{scope}",{k:[] for k in ("keyword","near","search","context")})
                for k,fn in [
                    ("keyword",lambda:store.fts_scored(user,sid,q,100)),
                    ("near",lambda:store.near_scored(user,sid,q,100)),
                    ("search",lambda:m.search(q,k=10)),
                    ("context",lambda:m.build_context(query=q))]:
                    d,_=timed(fn);vals[k].append(d)
    out={"ranker_and_scope_profile":{group:{metric:stats(rows) for metric,rows in vals.items()} for group,vals in metrics.items()}}
    store.close()
    # At most 8 clients, each with its own store connection. Query workload
    # is 32 unique tenant IDs; exact and common-topic arms separate.
    for kind in ("exact","broad"):
        for workers in (1,8):
            groups=[list(range(1+i,33,workers)) for i in range(workers)]
            stores=[SQLiteStore(a.db) for _ in groups]
            def worker(i):
                results=[]
                for u in groups[i]:
                    m=NoMem(db=stores[i],user_id=f"u{u:04d}",session_id="probe",scope="user",max_tokens=1000,counter=ApproxCounter(),strict_budget=True)
                    q="recordkeyzz000000" if kind=="exact" else TOPICS[u%len(TOPICS)]
                    dt,ctx=timed(lambda:m.build_context(query=q))
                    results.append((dt,any(int(v)!=u for v in MARK.findall(ctx.text)),ctx.tokens_used>1000))
                return results
            start=time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as e:
                rows=[r for rs in e.map(worker,range(workers)) for r in rs]
            elapsed=time.perf_counter()-start
            for s in stores:s.close()
            out[f"concurrent_{kind}_{workers}"]={"workers":workers,"queries":len(rows),"latency":stats([r[0] for r in rows]),"qps":round(len(rows)/elapsed,2),"isolation_violations":sum(r[1] for r in rows),"budget_overruns":sum(r[2] for r in rows)}
    Path(a.out).write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))

if __name__=="__main__":main()
