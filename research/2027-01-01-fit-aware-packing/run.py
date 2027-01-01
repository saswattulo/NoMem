"""Paired offline fixed-candidate benchmark. Outputs metrics only."""
import argparse, gzip, hashlib, json, random, statistics, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import nullcontext
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"benchmarks")]
from nomem import NoMem, ApproxCounter, ScriptCounter, Model2VecEmbedder, ConflictConfig
from longmemeval_bench import _clock,_parse_date
from render_cache import memoized
from packing import fit_aware
MODEL=None
def init(model):
    global MODEL
    MODEL=Model2VecEmbedder(model)

def evaluate(mem,q,gold,allowed,key,category,seq,scope=None,foreign=None):
    start=time.perf_counter()
    hits=mem.search_hits(q,200,scope=scope)
    search_ms=(time.perf_counter()-start)*1000
    ids=[h.message.id for h in hits]
    assert len(ids)==len(set(ids))<=200 and set(ids)<=allowed
    # Use identical candidates for both arms, including their original rank.
    had="search_hits" in vars(mem); old=vars(mem).get("search_hits")
    calls=0
    def frozen(query,k,scope=None):
        nonlocal calls
        assert query==q and k==200
        calls+=1
        return hits[:k]
    mem.search_hits=frozen
    result=[]
    try:
        modes=["native","fit_aware"]; modes=modes[seq%2:]+modes[:seq%2]
        for arm in modes:
            before=calls
            start=time.perf_counter()
            with memoized(mem,"lines"), (fit_aware(mem) if arm=="fit_aware" else nullcontext()):
                ctx=mem.build_context(q,scope=scope)
            ms=(time.perf_counter()-start)*1000
            packed={x.ref for x in ctx.log if x.action in ("added","retrieved") and isinstance(x.ref,int)}
            archival={x.ref for x in ctx.log if x.action=="retrieved" and isinstance(x.ref,int)}
            assert packed<=allowed and archival<=set(ids) and (foreign is None or foreign not in packed)
            assert ctx.tokens_used<=mem.max_tokens
            assert sum(mem.counter.count_message(x["role"],x["content"]) for x in ctx.messages)==ctx.tokens_used
            assert calls-before==1
            result.append(dict(qid=key,category=category,arm=arm,gold_n=len(gold),candidate_n=len(gold&set(ids)),
                pack_n=len(gold&packed),candidate_packed_n=len(gold&set(ids)&packed),archival_n=len(archival),
                packed_n_total=len(packed),tokens=ctx.tokens_used,budget=mem.max_tokens,search_ms=round(search_ms,3),
                packing_ms=round(ms,3),search_calls=1,context_search_replays=calls-before,
                packed_ids_digest=hashlib.sha256(",".join(map(str,sorted(packed))).encode()).hexdigest()))
        return result
    finally:
        if had: mem.search_hits=old
        else: del mem.search_hits

def lme(task):
    i,item=task
    key=item["question_id"]; mem=NoMem.deep_retrieval(counter=ApproxCounter(),session_id=key,
                  embedder=MODEL,guard_memories=False)
    allowed=set();gold=set()
    try:
        for sid,date,turns in zip(item["haystack_session_ids"],item["haystack_dates"],item["haystack_sessions"]):
            base=_parse_date(date)
            for j,turn in enumerate(turns):
                m=mem.add(turn["role"],turn["content"],timestamp=base+j*30)
                allowed.add(m.id)
                if turn.get("has_answer"): gold.add(m.id)
        assert gold
        with _clock(_parse_date(item["question_date"])):
            return evaluate(mem,item["question"],gold,allowed,key,item["question_type"],i)
    finally:
        mem.close()
        if hasattr(MODEL,"_mats"): MODEL._mats.clear()

def eligible(item, excluded):
    return (item["question_id"] not in excluded and not item["question_id"].endswith("_abs")
        and any(t.get("has_answer") for turns in item["haystack_sessions"] for t in turns))

def prior_ids(paths):
    out=set()
    for p in paths:
        if p.suffix==".json": out.update(json.loads(p.read_text()))
        else: out.update(json.loads(line)["qid"] for line in gzip.open(p,"rt"))
    return out

def summarize(rows):
    groups=defaultdict(list)
    for r in rows: groups[r["qid"]].append(r)
    assert all(len(v)==2 and {x["arm"] for x in v}=={"native","fit_aware"} for v in groups.values())
    def metrics(rs):
        def avg(f):return statistics.mean(f(r) for r in rs)
        return dict(n=len(rs),candidate_recall=avg(lambda r:r["candidate_n"]/r["gold_n"]),
          context_recall=avg(lambda r:r["pack_n"]/r["gold_n"]),
          complete=avg(lambda r:r["pack_n"]==r["gold_n"]),
          pooled=sum(r["pack_n"] for r in rs)/sum(r["gold_n"] for r in rs),
          packing_loss_n=sum(r["candidate_n"]-r["candidate_packed_n"] for r in rs),
          full_candidate_incomplete=sum(r["candidate_n"]==r["gold_n"] and r["pack_n"]<r["gold_n"] for r in rs),
          mean_tokens=avg(lambda r:r["tokens"]), mean_packed_items=avg(lambda r:r["packed_n_total"]),
          p50_packing_ms=statistics.median(r["packing_ms"] for r in rs),
          p95_packing_ms=sorted(r["packing_ms"] for r in rs)[max(0,(95*len(rs)+99)//100-1)])
    def compare(keys):
        pairs=[{r["arm"]:r for r in groups[k]} for k in keys]
        dd=[(p["fit_aware"]["pack_n"]-p["native"]["pack_n"])/p["native"]["gold_n"] for p in pairs]
        rng=random.Random(20270101)
        boot=sorted(statistics.mean(rng.choices(dd,k=len(dd))) for _ in range(5000))
        out={arm:metrics([p[arm] for p in pairs]) for arm in ("native","fit_aware")}
        out.update(delta=statistics.mean(dd),ci95=[boot[125],boot[4874]],
          improved=sum(d>0 for d in dd),regressed=sum(d<0 for d in dd),tied=sum(d==0 for d in dd),
          selection_changed=sum(p["native"]["packed_ids_digest"]!=p["fit_aware"]["packed_ids_digest"] for p in pairs))
        return out
    by=defaultdict(list)
    for k,v in groups.items(): by[v[0]["category"]].append(k)
    return {"overall":compare(sorted(groups)), "categories":{k:compare(sorted(v)) for k,v in sorted(by.items())}}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--model",required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=3)
    ap.add_argument("--prior",type=Path,nargs="+",required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    data=json.loads(a.data.read_text()); excluded=prior_ids(a.prior)
    pool=sorted((x for x in data if eligible(x,excluded)),key=lambda x:x["question_id"])
    multi=[x for x in pool if x["question_type"]=="multi-session"]
    other=[x for x in pool if x["question_type"]!="multi-session"]
    rng=random.Random(20270101)
    sample=rng.sample(multi,20)+rng.sample(other,20)
    manifest=dict(seed=20270101,data_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
          prior_ids=len(excluded),eligible_multi=len(multi),eligible_other=len(other),
          selected=[x["question_id"] for x in sample],
          model_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(a.model).iterdir() if p.is_file()},
          source_commit="e084817b0b43c5903451e8b5cf1ad8fd97deef57",counter="ApproxCounter",budget=4000,k=200,
          protocol_sha256=hashlib.sha256((Path(__file__).parent/"PROTOCOL.md").read_bytes()).hexdigest(),
          policy_sha256=hashlib.sha256((Path(__file__).parent/"packing.py").read_bytes()).hexdigest(),
          api_calls=0,api_cost_usd=0)
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    rows=[]
    with (a.out/"rows.jsonl").open("w") as f, ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.model,)) as ex:
        fs=[ex.submit(lme,t) for t in enumerate(sample)]
        for done in as_completed(fs):
            r=done.result();rows.extend(r)
            for x in r:f.write(json.dumps(x)+"\n")
            f.flush(); print(f"{len(rows)//2}/40 pairs",flush=True)
    s=summarize(rows);s.update(queries=len(rows)//2,builds=len(rows),scope_violations=0,budget_violations=0,api_cost_usd=0)
    (a.out/"summary.json").write_text(json.dumps(s,indent=2)+"\n")
    print(json.dumps(s,indent=2),flush=True)
if __name__=="__main__": main()
