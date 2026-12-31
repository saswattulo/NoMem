"""NoMem 0.10.0 shared-SQLite scale test (native APIs only; no LLM).
Staged workload: 1,000 tenants, 100 messages each; then one tenant grows
to 100,000 messages, retaining the other 999 tenants. Synthetic text.
"""
import argparse, collections, json, os, random, re, resource, sqlite3, statistics, sys, time
from pathlib import Path
from nomem import NoMem, SQLiteStore, ApproxCounter, __version__

TOPICS = ("travel planning", "inventory forecast", "software testing",
          "customer support", "bike maintenance", "project review",
          "river photography", "book recommendation", "database tuning",
          "meeting notes", "delivery schedule", "garden care")
DETAILS = ("the outline includes a revised checklist and supporting notes",
           "review the reference and keep the completed summary available",
           "the discussion covers several alternatives and their tradeoffs",
           "the next action depends on the outstanding requirements",
           "the report compares the measurements and captures the findings",
           "the team discussed possible changes to the original design")
MARK = re.compile(r"tenantmarkzz(\d{4,})")
COMMIT = "e084817b0b43c5903451e8b5cf1ad8fd97deef57"

def msg(u, j):
    return (f"tenantmarkzz{u:04d} recordkeyzz{j:06d} "
            f"{TOPICS[(j*7+u)%len(TOPICS)]}; {DETAILS[(j*13+u)%len(DETAILS)]}.")

def stats(xs):
    a=sorted(xs)
    if not a:return {}
    return {"n":len(a),"p50_ms":round(statistics.median(a),3),
            "p95_ms":round(a[int((len(a)-1)*.95)],3),
            "p99_ms":round(a[int((len(a)-1)*.99)],3),
            "mean_ms":round(statistics.mean(a),3),"max_ms":round(a[-1],3)}

def rss():
    with open("/proc/self/status") as f:
        return {x.split(":")[0]:round(int(x.split()[1])/1024,2) for x in f if x.startswith(("VmRSS:", "VmHWM:"))}

def run(args):
    db=Path(args.db)
    if db.exists() and not args.resume: raise SystemExit("use a new database path or pass --resume")
    store=SQLiteStore(str(db))
    assert store.fts_enabled
    counter=ApproxCounter()
    counts=[0]*args.users
    if args.resume:
        for u,n in store.conn.execute("SELECT user_id, COUNT(*) FROM messages GROUP BY user_id"):
            counts[int(u[1:])]=n
    sample=collections.defaultdict(list)
    result={"version":__version__,"commit":COMMIT,"python":sys.version,"sqlite":sqlite3.sqlite_version,
            "users":args.users,"target_balanced_depth":args.balanced,"target_deep_depth":args.deep,
            "configuration":{"scope":"user","embedding":None,"annotate":True,"conflicts":True,
                             "guard_memories":True,"budget":1000,"counter":"ApproxCounter","strict_budget":True,
                             "sessions":"100 messages per session; identical session IDs across tenants",
                             "write":"native add() one committed transaction per message",
                             "read":"serial within one process, shared SQLite disk database"},
            "stages":[]}
    if args.resume:
        result=json.loads(Path(args.out).read_text())
        result["resume_note"]="Stopped after first full-durability checkpoint; resumed native API ingestion with explicitly chosen SQLite synchronous mode."
    start=time.perf_counter()
    initial_total=sum(counts)
    total=initial_total
    write_times=[]
    rng=random.Random(20261231)
    last=time.perf_counter()
    chars=store.conn.execute("SELECT COALESCE(SUM(length(content)),0) FROM messages").fetchone()[0]
    if args.sync=="NORMAL": store.conn.execute("PRAGMA synchronous=NORMAL")
    sync=store.conn.execute("PRAGMA synchronous").fetchone()[0]
    print(f"resume={args.resume}; initial_messages={total:,}; synchronous={sync}; target={args.users*args.balanced+max(0,args.deep-args.balanced):,}",flush=True)
    def report():
        tmp=Path(args.out+".tmp");tmp.write_text(json.dumps(result,indent=2));tmp.replace(args.out)
    def mem(u,sid,scope="user"):
        return NoMem(db=store,user_id=f"u{u:04d}",session_id=sid,scope=scope,
                     max_tokens=1000,counter=counter,strict_budget=True)
    def grow(u,end):
        nonlocal total,last,chars
        m=None
        for j in range(counts[u],end):
            if m is None or j%100==0:
                m=mem(u,f"s{j//100:05d}")
            content=msg(u,j)
            t=time.perf_counter()
            m.add("user" if j%2==0 else "assistant",content,timestamp=1700000000+j*60)
            write_times.append((time.perf_counter()-t)*1000)
            counts[u]+=1; total+=1; chars+=len(content)
            if (total-initial_total)%5000==0:
                now=time.perf_counter()
                print(f"ingested {total:,} at {5000/(now-last):.1f} msg/s; db={db.stat().st_size/1e6:.1f} MB",flush=True)
                last=now
    def stage(name, mode):
        store.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        elapsed=time.perf_counter()-start
        base={"name":name,"messages":total,"active_users":sum(x>0 for x in counts),
             "min_per_user":min(counts),"max_per_user":max(counts),"ingest_wall_through_stage_s":round(elapsed,3),
             "ingest_stage_rate_messages_s":round(len(write_times)/max(1e-9,sum(write_times)/1000),2),
             "sqlite_synchronous":sync,"write":stats(write_times),"db_bytes":db.stat().st_size,
             "bytes_per_msg":round(db.stat().st_size/total,2),"average_content_chars":round(chars/total,2),
             "rss_before_queries_mib":rss()}
        # Query cohort across all 1000 users; a deterministic random sample for
        # common broad topic searches and 20 additional deep-user queries.
        n=min(args.query_users,args.users)
        cohort=rng.sample(list(range(args.users)),n)
        if 0 not in cohort: cohort[0]=0
        outcomes={}
        def test(label, cases):
            search_t=[];context_t=[]; searches=contexts=violations=leaks=0
            for u,j,query in cases:
                m=mem(u,"probe")
                t=time.perf_counter();hits=m.search(query,k=10);search_t.append((time.perf_counter()-t)*1000)
                t=time.perf_counter();ctx=m.build_context(query=query);context_t.append((time.perf_counter()-t)*1000)
                target=f"recordkeyzz{j:06d}"
                searches+=any(target in h.content and f"tenantmarkzz{u:04d}" in h.content for h in hits)
                contexts+=target in ctx.text and f"tenantmarkzz{u:04d}" in ctx.text
                violations+=ctx.tokens_used>1000
                leaks+=any(int(x)!=u for h in hits for x in MARK.findall(h.content))
                leaks+=any(int(x)!=u for x in MARK.findall(ctx.text))
            outcomes[label]={"queries":len(cases),"search":stats(search_t),"context":stats(context_t),
                             "target_in_top10":searches,"target_in_context":contexts,
                             "scope_leak_operations":leaks,"budget_overruns":violations}
        test("exact_record",[(u,0,"recordkeyzz000000") for u in cohort])
        # Broad query tests search/assembly latency, not recall: target record
        # is arbitrary, so exclude its hit rate from interpretation.
        test("broad_topic",[(u,0,TOPICS[u%len(TOPICS)]) for u in cohort[:min(40,n)]])
        if counts[0]>=10000:
            indexes=[round((counts[0]-1)*i/19) for i in range(20)]
            test("deep_user_exact",[(0,j,f"recordkeyzz{j:06d}") for j in indexes])
            test("deep_user_broad",[(0,0,t) for t in TOPICS])
        # Full isolation coverage: one exact-record search per tenant, target shared
        # between users. Already covered cohort; test remaining separately.
        if mode=="balanced" and n<args.users:
            test("remaining_tenants_exact",[(u,0,"recordkeyzz000000") for u in range(args.users) if u not in set(cohort)])
        base["read"]=outcomes;base["rss_after_queries_mib"]=rss()
        base["row_count_verified"]=store.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        base["user_count_verified"]=store.conn.execute("SELECT COUNT(DISTINCT user_id) FROM messages").fetchone()[0]
        base["integrity"]=store.conn.execute("PRAGMA quick_check").fetchone()[0]
        result["stages"].append(base)
        print("STAGE "+json.dumps(base),flush=True)
        report();write_times.clear()
    # Stages can be independently configured; no direct bulk inserts.
    for depth in sorted(set([min(10,args.balanced),args.balanced])):
        if min(counts)>=depth:continue
        for u in range(args.users): grow(u,depth)
        stage(f"balanced_{depth}", "balanced" if depth==args.balanced else "pilot")
    for depth in sorted(set([min(10000,args.deep),args.deep])):
        if depth<=counts[0]:continue
        grow(0,depth);stage(f"deep_user_{depth}","deep")
    result["completed"]=True;result["actual_messages"]=total
    result["elapsed_s_resumed_portion"]=round(time.perf_counter()-start,3)
    result["counts"]={"min":min(counts),"max":max(counts),"total":sum(counts)}
    report();store.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--db",default="run/tenant.db")
    p.add_argument("--out",default="run/results.json")
    p.add_argument("--users",type=int,default=1000)
    p.add_argument("--balanced",type=int,default=100)
    p.add_argument("--deep",type=int,default=100000)
    p.add_argument("--query-users",type=int,default=60)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--sync",choices=["FULL","NORMAL"],default="FULL")
    run(p.parse_args())
