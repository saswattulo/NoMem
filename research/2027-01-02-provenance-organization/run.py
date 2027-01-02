"""No-model-call fresh LME provenance experiment; output numeric aggregates only."""
import argparse, gzip, hashlib, json, random, statistics as st, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from itertools import combinations
ROOT=Path(__file__).resolve().parents[2]
R=Path(__file__).parent
sys.path[:0]=[str(ROOT),str(ROOT/"benchmarks"),str(ROOT/"research/2027-01-01-multihop-topic-coverage")]
from nomem import NoMem,ApproxCounter,Model2VecEmbedder
from longmemeval_bench import _clock,_parse_date
from render_memo import memoized_lines
from organize import Source,ARMS,route,route_v2,order_v2,verify
MODEL=None
DATA_HASH="d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
MODEL_HASH={"config.json":"2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553","tokenizer.json":"e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50","model.safetensors":"f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2"}
HEAD="Relevant earlier context:"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def init(model):
    global MODEL
    MODEL=Model2VecEmbedder(model)
def trace(mem,q,hits,allowed):
    orig=mem._retrieved_block; prev=mem.search_hits; capture=[]; calls=0
    def search(query,k=None,*,scope=None):
        nonlocal calls
        assert query==q and k==200 and scope=="session"
        calls+=1
        return hits
    def block(items):
        v=orig(items);capture[:]=[(tuple(items),v)];return v
    mem.search_hits=search;mem._retrieved_block=block
    try:
        with memoized_lines(mem):ctx=mem.build_context(q)
    finally:
        mem.search_hits=prev;mem._retrieved_block=orig
    expected={e.ref for e in ctx.log if e.action=="retrieved" and isinstance(e.ref,int)}
    working=[e.ref for e in ctx.log if e.action=="added" and isinstance(e.ref,int)][::-1]
    assert calls==1 and len(working)==len(set(working)) and not expected&set(working)
    assert (expected|set(working))<=allowed and expected<={h.message.id for h in hits}
    assert sum(mem.counter.count_message(m["role"],m["content"]) for m in ctx.messages)==ctx.tokens_used<=4000
    if not expected:return ctx,[],working,None
    items,render=capture[0];loc=[i for i,m in enumerate(ctx.messages) if m==render]
    assert len(loc)==1 and {m.id for m in items}==expected
    assert not mem.guard_memories and not mem.update_labels
    notes=mem._conflict_notes(list(items))
    lines=[(m,mem._retrieved_line(m,"",notes.get(m.id,""))) for m in items]
    assert "\n".join([HEAD,*[line for m,line in lines]])==render["content"]
    return ctx,lines,working,loc[0]

def measure(blocks,working,gold,meta,weights,pairs):
    ids=[b.id for b in blocks]+working;pos={i:p for p,i in enumerate(ids)}
    gp=sorted(pos[i] for i in gold if i in pos)
    offsets=[0]
    for i in ids:offsets.append(offsets[-1]+weights[i])
    gp_set=set(gp)
    gap=None if len(gp)<2 else gp[-1]-gp[0]+1-len(gp)
    # Additive per-block ApproxCounter weights, not actual tokenizer offsets.
    token_gap=sum(weights[ids[i]] for i in range(gp[0],gp[-1]+1) if i not in gp_set) if gap is not None else None
    pp=[abs(pos[a]-pos[b]) for a,b in pairs if a in pos and b in pos]
    gg=[abs(pos[a]-pos[b]) for a,b in pairs if a in pos and b in pos and (a in gold or b in gold)]
    ss={meta[i][0] for i in ids}
    return dict(gap=gap,token_gap=token_gap,first=gp[0] if gp else None,first_weight=offsets[gp[0]] if gp else None,
                adjacent_pairs=len(pp),mean_adjacent_distance=st.mean(pp) if pp else None,
                gold_adjacent_pairs=len(gg),mean_gold_adjacent_distance=st.mean(gg) if gg else None,
                packed_sessions=len(ss))
def run_item(item):
    mem=NoMem.deep_retrieval(counter=ApproxCounter(),session_id=item["question_id"],embedder=MODEL,guard_memories=False)
    meta={};gold=set();pairs=[];messages={}
    try:
        for sid,date,turns in zip(item["haystack_session_ids"],item["haystack_dates"],item["haystack_sessions"]):
            base=_parse_date(date);last=None
            for j,t in enumerate(turns):
                m=mem.add(t["role"],t["content"],timestamp=base+j*30)
                assert m.role==t["role"]
                meta[m.id]=(sid,j,m.role);messages[m.id]=m
                if last is not None and last.role=="user" and m.role=="assistant":pairs.append((last.id,m.id))
                last=m
                if t.get("has_answer"):gold.add(m.id)
        assert gold
        q=item["question"];t0=time.perf_counter()
        with _clock(_parse_date(item["question_date"])):
            hits=mem.search_hits(q,200,scope="session")
            ctx,lines,working,loc=trace(mem,q,hits,set(meta))
        build_ms=(time.perf_counter()-t0)*1000
        blocks=[Source(m.id,m.role,meta[m.id][0],meta[m.id][1],line) for m,line in lines]
        packed={b.id for b in blocks}|set(working)
        weights={b.id:mem.counter.count_message("system",b.line) for b in blocks}
        weights.update({i:mem.counter.count_message(messages[i].role,messages[i].content) for i in working})
        found=gold&packed;candidate={h.message.id for h in hits}
        gold_sessions=set(item["answer_session_ids"])
        rows=[]
        for arm in ARMS:
            t0=time.perf_counter();b=order_v2(blocks,arm,q);verify(blocks,b)
            changed=[z.id for z in b]!=[z.id for z in blocks]
            if loc is not None:
                mm=list(ctx.messages);mm[loc]={"role":mm[loc]["role"],"content":"\n".join([HEAD,*[z.line for z in b]])}
                assert sum(mem.counter.count_message(m["role"],m["content"]) for m in mm)==ctx.tokens_used
                assert mm[:loc]==ctx.messages[:loc] and mm[loc+1:]==ctx.messages[loc+1:]
                if not changed:assert mem._render(mm)==ctx.text
            else:assert not changed
            assert {z.id for z in b}|set(working)==packed
            if arm.startswith("routed") and route_v2(q)=="native":assert not changed
            elapsed=(time.perf_counter()-t0)*1000
            rows.append(dict(qid=item["question_id"],category=item["question_type"],route=route_v2(q),arm=arm,changed=changed,
                         gold_n=len(gold),packed_n=len(found),candidate_n=len(gold&candidate),complete=found==gold,
                         gold_sessions_n=len(gold_sessions),gold_sessions_packed=len(gold_sessions&{meta[i][0] for i in packed}),
                         archival=len(blocks),working=len(working),tokens=ctx.tokens_used,build_ms=round(build_ms,3),order_ms=round(elapsed,3),
                         **measure(b,working,gold,meta,weights,pairs)))
        return rows
    finally:
        mem.close()
        if hasattr(MODEL,"_mats"):MODEL._mats.clear()
def summary(rows):
    groups=defaultdict(dict)
    for r in rows:groups[r["qid"]][r["arm"]]=r
    assert all(set(p)==set(ARMS) for p in groups.values())
    native=[p["native"] for p in groups.values()]
    primary=[r for r in native if r["route"]!="native" and r["complete"] and r["gap"] is not None]
    def table(keys):
        pp=[groups[k] for k in keys];out={}
        for arm in ARMS:
            rr=[p[arm] for p in pp];tt=[r for r in rr if r["gap"] is not None]
            dd=[p[arm]["gap"]-p["native"]["gap"] for p in pp if p["native"]["gap"] is not None]
            rng=random.Random(20270102);boot=sorted(st.mean(rng.choices(dd,k=len(dd))) for _ in range(4000)) if dd else []
            def med(k,rs=tt):
                xx=[r[k] for r in rs if r[k] is not None]
                return st.median(xx) if xx else None
            out[arm]=dict(n=len(rr),traceable=len(tt),changed=sum(r["changed"] for r in rr),
                context_recall=st.mean(r["packed_n"]/r["gold_n"] for r in rr) if rr else None,
                complete=sum(r["complete"] for r in rr),median_gap=med("gap"),median_token_gap=med("token_gap"),
                median_first=med("first"),median_first_weight=med("first_weight"),
                median_adjacent_distance=med("mean_adjacent_distance",rr),median_gold_adjacent_distance=med("mean_gold_adjacent_distance",rr),
                closer=sum(d<0 for d in dd),farther=sum(d>0 for d in dd),tied=sum(d==0 for d in dd),
                mean_paired_gap_delta=st.mean(dd) if dd else None,bootstrap_mean_delta_ci95=[boot[100],boot[3899]] if boot else None,
                median_order_ms=med("order_ms",rr))
        return out
    all_table=table([r["qid"] for r in native]);act=table([r["qid"] for r in primary]);controls=table([r["qid"] for r in native if r["route"]=="native"])
    a,b=act["native"],act["routed_origin"]
    reduction=(1-b["median_gap"]/a["median_gap"]) if a["median_gap"] else None
    gate=dict(n_at_least_12=len(primary)>=12,median_gap_improvement_at_least_20pct=reduction is not None and reduction>=.2,
      first_rank_nonregression=a["median_first"] is not None and b["median_first"]<=a["median_first"]+1,
      fallback_unchanged=controls["routed_origin"]["changed"]==0,invariants=True)
    return dict(n=len(native),arm_evaluations=len(rows),context_builds=len(native),scope_violations=0,budget_violations=0,
                api_cost_usd=0,route_counts=dict(Counter(r["route"] for r in native)),category_counts=dict(Counter(r["category"] for r in native)),
                all=all_table,active_complete=act,controls=controls,primary_gap_reduction=reduction,gate=gate,advance=all(gate.values()))
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True,type=Path);p.add_argument("--model",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--workers",type=int,default=5)
    p.add_argument("--prior",nargs="+",type=Path,required=True)
    a=p.parse_args();assert sha(a.data)==DATA_HASH and all(sha(a.model/k)==v for k,v in MODEL_HASH.items())
    excluded=set()
    for f in a.prior:
        with (gzip.open(f,"rt") if f.suffix==".gz" else f.open()) as fp:excluded.update(json.loads(s)["qid"] for s in fp)
    assert len(excluded)==104
    d=json.loads(a.data.read_text())
    pool=sorted([x for x in d if x["question_id"] not in excluded and not x["question_id"].endswith("_abs") and any(t.get("has_answer") for ts in x["haystack_sessions"] for t in ts)],key=lambda x:x["question_id"])
    active=[x for x in pool if route_v2(x["question"])!="native" and x["question_type"]=="multi-session"]
    m=[x for x in pool if route_v2(x["question"])=="native" and x["question_type"]=="multi-session"]
    o=[x for x in pool if route_v2(x["question"])=="native" and x["question_type"]!="multi-session"]
    rng=random.Random(20270102);cn=min(10,len(m));sample=rng.sample(active,min(40,len(active)))+rng.sample(m,cn)+rng.sample(o,min(20-cn,len(o)))
    assert not excluded&{x["question_id"] for x in sample}
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=dict(data_sha256=DATA_HASH,model_sha256=MODEL_HASH,prior_ids=len(excluded),prior_sha256={f.parent.name+"/"+f.name:sha(f) for f in a.prior},eligible=len(pool),
     v1_routes=dict(Counter(route(x["question"]) for x in pool)),v2_routes=dict(Counter(route_v2(x["question"]) for x in pool)),eligible_active_multi=len(active),
     eligible_native_multi=len(m),selected=[x["question_id"] for x in sample],seed=20270102,budget=4000,counter="ApproxCounter",k=200,
     protocol_sha256={f:sha(R/f) for f in ("PROTOCOL.md","PROTOCOL_V2.md","organize.py","run.py")})
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Frozen sample",len(sample),"active pool",len(active),flush=True)
    rows=[]
    with (a.out/"rows.jsonl").open("w") as fp,ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.model),)) as ex:
        fs=[ex.submit(run_item,x) for x in sample]
        for f in as_completed(fs):
            rr=f.result();rows+=rr
            for r in rr:fp.write(json.dumps(r)+"\n")
            fp.flush();print(len(rows)//len(ARMS),"/",len(sample),flush=True)
    s=summary(rows);(a.out/"summary.json").write_text(json.dumps(s,indent=2)+"\n")
    print("Primary gate:",s["gate"],"advance",s["advance"],flush=True)
if __name__=="__main__":main()
