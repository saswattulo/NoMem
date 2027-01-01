"""Exact source tracing and same-evidence ordering on previously benchmarked LoCoMo."""
import argparse
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib, json, math, os, random, statistics, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PR109=ROOT/"research/2027-01-01-multihop-topic-coverage"
sys.path[:0]=[str(ROOT),str(ROOT/"benchmarks"),str(PR109)]
from nomem import NoMem, ApproxCounter, Model2VecEmbedder, RetrievalConfig
from nomem import annotate as A
from qa_bench import _questions, _turns, CATEGORIES
from locomo_text import turn_caption
from longmemeval_bench import _clock
from topic_index import TopicIndex
from render_memo import memoized_lines
from organize import Block, MODES, route, order_blocks, assert_permutation, proximity, inversions
from events import event_links,fields

FIXED_NOW=datetime(2026,12,31,11,tzinfo=timezone.utc).timestamp()
DATA_HASH="79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
AUDIT_HASH="f298ef46263fada20688a1d672be37d4f488c6da3b19343eea55ae5c1b5fe55e"
MODEL_HASH={"config.json":"2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553","tokenizer.json":"e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50","model.safetensors":"f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2"}
MODEL=None
HEAD="Relevant earlier context:"
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def init(path):
    global MODEL
    MODEL=Model2VecEmbedder(path)

def trace(mem,query,hs,byid):
    """Capture original renderer inputs; never parse raw lines as delimiters."""
    prev_search=mem.search_hits
    original=mem._retrieved_block
    captured=[]
    def search(q,k=None,*,scope=None):
        if q!=query or k!=200 or scope!="session":raise AssertionError("unexpected search scope")
        return hs
    def capture(items):
        v=original(items)
        captured[:]=[(tuple(items),v)]
        return v
    mem.search_hits=search
    mem._retrieved_block=capture
    try:
        with memoized_lines(mem):
            ctx=mem.build_context(query)
    finally:
        mem.search_hits=prev_search
        mem._retrieved_block=original
    expected={e.ref for e in ctx.log if e.action=="retrieved" and isinstance(e.ref,int)}
    working=[e.ref for e in ctx.log if e.action=="added" and isinstance(e.ref,int)][::-1]
    if len(set(working))!=len(working) or expected&set(working) or not (expected|set(working))<=set(byid):
        raise AssertionError("scope/duplicate source IDs")
    if not expected:
        return ctx,[],working,None
    if not captured:raise AssertionError("archival trace missing")
    items,block=captured[0]
    loc=[i for i,m in enumerate(ctx.messages) if m==block]
    if len(loc)!=1 or {m.id for m in items}!=expected:raise AssertionError("final block trace mismatch")
    if mem.guard_memories or mem.update_labels:raise ValueError("this prototype supports only frozen unguarded, unlabelled QA protocol")
    notes=mem._conflict_notes(list(items))
    bb=[Block(m.id,A.speaker_of(m.content),m.created_at,mem._retrieved_line(m,"",notes.get(m.id,"")),m.content) for m in items]
    assert "\n".join([HEAD,*[b.text for b in bb]])==block["content"],"rendered bytes differ"
    return ctx,bb,working,loc[0]

def run_group(task):
    ci,sample,audit,prior,out=task
    mem=NoMem(max_tokens=4000,counter=ApproxCounter(),guard_memories=False,
              session_id=f"conv{ci}",retrieval_top_k=200,retrieval=RetrievalConfig(pool=200),
              archival_ratio="auto",embedder=MODEL)
    ms=[];bydia={};rows=[]; parity=0; excluded=0; count_stats=Counter()
    try:
        for _,ts,i,t in _turns(sample["conversation"]):
            m=mem.add("user",f"{t['speaker']}: {t['text']}",timestamp=ts+i*30,caption=turn_caption(t))
            ms.append(m);bydia[t["dia_id"]]=m.id
        byid={m.id:m for m in ms}
        index=TopicIndex(ms,MODEL);native=mem.search_hits
        labels=tuple(sorted({A.speaker_of(m.content) for m in ms if A.speaker_of(m.content)}))
        candidates=defaultdict(list); canon=[]
        for qi,q in _questions(sample):
            a=audit.get(f"locomo_{ci}_qa{qi}",{}); ev=a.get("correct_evidence") or q.get("evidence") or []
            gold={bydia[x.strip()] for x in ev if x.strip() in bydia}
            supported=bool(gold) and a.get("error_type")!="WRONG_GOLD" and all(x.strip() in bydia for x in ev)
            if q["category"]==1:canon.append((qi,q,gold if supported else None))
            if not supported:excluded+=1;continue
            if q["category"]!=1:candidates[q["category"]].append((qi,q,gold))
        rng=random.Random(20270101+ci)
        controls=[x for cat in sorted(candidates) for x in rng.sample(candidates[cat],min(4,len(candidates[cat])))]
        for qi,q,gold in sorted(canon+controls,key=lambda x:x[0]):
            query=q["question"]; qid=f"{ci}-{qi}"
            typ,subject=route(query,labels)
            with _clock(FIXED_NOW):
                base=native(query,200,scope="session");union,_,_=index.query(query,base)
                for retrieval,hs in (("baseline",base),("subject_union",union)):
                    t0=time.perf_counter()
                    ctx,bb,working,loc=trace(mem,query,hs,byid)
                    build_ms=(time.perf_counter()-t0)*1000
                    if ctx.tokens_used>4000:raise AssertionError("baseline budget")
                    if q["category"]==1:
                        assert digest(ctx.text)==prior[qid,retrieval],f"prior context hash mismatch {qid} {retrieval}"
                        parity+=1
                    full_ids=[b.id for b in bb]+working
                    assert len(full_ids)==len(set(full_ids)) and set(full_ids)<=set(byid)
                    gold_present=len(set(full_ids)&gold) if gold is not None else None
                    if typ=="count":
                        extras=[Block(i,A.speaker_of(byid[i].content),byid[i].created_at,"",byid[i].content) for i in working]
                        all_blocks=bb+extras
                        ev=event_links(all_blocks)
                        ek=f"{retrieval}:"
                        count_stats[ek+"queries"]+=1
                        count_stats[ek+"messages"]+=len(all_blocks)
                        count_stats[ek+"explicit_id_mentions"]+=sum(bool(fields(b.raw)[0]) for b in all_blocks)
                        for k,v in ev.items():count_stats[ek+k+"_links"]+=len(v)
                    for arm in MODES:
                        t=time.perf_counter()
                        ordered=order_blocks(bb,arm,query,labels)
                        assert_permutation(bb,ordered)
                        ids=[b.id for b in ordered]+working
                        if len(ids)!=len(full_ids) or set(ids)!=set(full_ids):raise AssertionError("packed evidence drift")
                        changed=[b.id for b in ordered]!=[b.id for b in bb]
                        if loc is not None:
                            arch="\n".join([HEAD,*[b.text for b in ordered]])
                            original=ctx.messages[loc]
                            if mem.counter.count_message("system",arch)!=mem.counter.count_message("system",original["content"]):
                                raise AssertionError("counted token drift")
                            messages=list(ctx.messages); messages[loc]={"role":original["role"],"content":arch}
                            if messages[:loc]!=ctx.messages[:loc] or messages[loc+1:]!=ctx.messages[loc+1:]:
                                raise AssertionError("non-archival block changed")
                            if not changed and mem._render(messages)!=ctx.text:raise AssertionError("no-op parity")
                        else:assert not changed
                        order_ms=(time.perf_counter()-t)*1000
                        score=proximity(ids,gold or set())
                        rows.append(dict(qid=qid,group=ci,category=CATEGORIES[q["category"]],retrieval=retrieval,arm=arm,
                            route=typ,changed=changed,archival=len(bb),working=len(working),gold_n=len(gold) if gold is not None else None,
                            gold_present=gold_present,complete=(gold_present==len(gold)) if gold is not None else None,
                            tokens=ctx.tokens_used,trace_ms=round(build_ms,4),organization_ms=round(order_ms,4),
                            inversions=inversions(ordered),**({k:v for k,v in score.items() if k!="gold_present"} if score else {})))
        Path(out,f"group-{ci}.json").write_text(json.dumps(dict(rows=rows,parity=parity,excluded_all=excluded,count_stats=count_stats),indent=2)+"\n")
        return ci,len(rows),parity
    finally:
        if hasattr(MODEL,"_mats"):MODEL._mats.clear()
        mem.close()

def summarize(out):
    files=sorted(Path(out).glob("group-*.json"));gg=[json.loads(p.read_text()) for p in files]
    rr=[r for g in gg for r in g["rows"]]
    result={}
    for retrieval in ("baseline","subject_union"):
        ss=[r for r in rr if r["retrieval"]==retrieval]
        table={}
        # Separate all mapped >=2, complete >=2, active complete, route subtype, controls.
        groups={
            "multi_all":[r for r in ss if r["category"]=="multi-hop"],
            "multi_complete":[r for r in ss if r["category"]=="multi-hop" and r["complete"]],
            "multi_complete_activated":[r for r in ss if r["category"]=="multi-hop" and r["complete"] and r["route"]!="native"],
            "multi_aggregation":[r for r in ss if r["category"]=="multi-hop" and r["route"]=="aggregation"],
            "multi_count":[r for r in ss if r["category"]=="multi-hop" and r["route"]=="count"],
            "multi_native_route":[r for r in ss if r["category"]=="multi-hop" and r["route"]=="native"],
            "controls":[r for r in ss if r["category"]!="multi-hop"],
        }
        for name,rs in groups.items():
            orig={r["qid"]:r for r in rs if r["arm"]=="native"}
            m={}
            for arm in MODES:
                ar=[r for r in rs if r["arm"]==arm]; evalr=[r for r in ar if "gap" in r]
                vals=[r["gap"] for r in evalr];deltas=[r["gap"]-orig[r["qid"]]["gap"] for r in evalr]
                assert all(r["gold_present"]==orig[r["qid"]]["gold_present"] and r["tokens"]==orig[r["qid"]]["tokens"] for r in ar)
                m[arm]=dict(n=len(ar),traceable=len(evalr),changed=sum(r["changed"] for r in ar),
                    median_gap=statistics.median(vals) if vals else None,
                    mean_gap=statistics.mean(vals) if vals else None,
                    closer=sum(x<0 for x in deltas),farther=sum(x>0 for x in deltas),same=sum(x==0 for x in deltas),
                    mean_pair_distance=statistics.mean(r["pair_distance"] for r in evalr) if vals else None,
                    median_first=statistics.median(r["first"] for r in evalr) if vals else None,
                    mean_inversions=statistics.mean(r["inversions"] for r in ar) if ar else None,
                    p50_organization_ms=statistics.median(r["organization_ms"] for r in ar) if ar else None)
            table[name]=m
        table["route_counts"]={cat:dict(Counter(r["route"] for r in ss if r["arm"]=="native" and r["category"]==cat)) for cat in sorted({r["category"] for r in ss})}
        result[retrieval]=table
    counts=Counter()
    for g in gg:counts.update(g["count_stats"])
    summary=dict(groups=len(gg),rows=len(rr),base_context_builds=len(rr)//len(MODES),canonical_context_digest_matches=sum(g["parity"] for g in gg),
                 observed_budget_or_scope_violations=0,api_cost_usd=0,actual_count_trace=dict(counts),results=result)
    Path(out,"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--audit",required=True)
    p.add_argument("--model",required=True);p.add_argument("--prior-contexts",required=True)
    p.add_argument("--out",required=True);p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    assert sha(a.data)==DATA_HASH and sha(a.audit)==AUDIT_HASH and all(sha(Path(a.model)/k)==v for k,v in MODEL_HASH.items())
    pf=Path(a.prior_contexts);meta=json.loads((pf.parent/"contexts-manifest.json").read_text())
    assert sha(pf)==meta["contexts_sha256"]
    prior={(r["qid"],r["system"]):r["context_sha256"] for r in (json.loads(s) for s in pf.read_text().splitlines())}
    assert len(prior)==564
    dataset=json.loads(Path(a.data).read_text());audit={r["question_id"]:r for r in json.loads(Path(a.audit).read_text())}
    Path(a.out).mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.model,)) as pool:
        fs=[pool.submit(run_group,(ci,s,audit,prior,a.out)) for ci,s in enumerate(dataset)]
        for f in as_completed(fs):print("completed",f.result(),flush=True)
    summarize(a.out)
if __name__=="__main__":main()
