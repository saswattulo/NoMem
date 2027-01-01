"""Metric-only offline paired LoCoMo evidence run; no reader/judge calls."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"benchmarks")]
from nomem import NoMem, ApproxCounter, Model2VecEmbedder, RetrievalConfig
from qa_bench import _questions, _turns, CATEGORIES
from locomo_text import turn_caption
from render_memo import memoized_lines
from longmemeval_bench import _clock
from topic_index import TopicIndex, MODES

FIXED_NOW=datetime(2026,12,31,11,tzinfo=timezone.utc).timestamp()
MODEL=None
AUDIT_HASH="f298ef46263fada20688a1d672be37d4f488c6da3b19343eea55ae5c1b5fe55e"
DATA_HASH="79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
MODEL_HASH={"config.json":"2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553","tokenizer.json":"e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50","model.safetensors":"f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2"}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def init(path):
    global MODEL
    MODEL=Model2VecEmbedder(path)

def run_group(task):
    ci,sample,audit,out=task
    mem=NoMem(max_tokens=4000,counter=ApproxCounter(),guard_memories=False,
        session_id=f"conv{ci}",retrieval_top_k=200,retrieval=RetrievalConfig(pool=200),
        archival_ratio="auto",embedder=MODEL)
    messages=[]; by_dia={}; rows=[]; excluded=0
    try:
        for _,ts,i,t in _turns(sample["conversation"]):
            m=mem.add("user",f"{t['speaker']}: {t['text']}",timestamp=ts+i*30,caption=turn_caption(t))
            messages.append(m); by_dia[t["dia_id"]]=m.id
        index=TopicIndex(messages,MODEL)
        native=mem.search_hits; native_pack=mem._packing_order
        # Previously evaluated conversations, grouped 0/1/2 vs 3..9.
        # All audited eligible multi-hop + seeded 4 controls per other category.
        eligible=defaultdict(list)
        for qi,q in _questions(sample):
            a=audit.get(f"locomo_{ci}_qa{qi}",{})
            ev=a.get("correct_evidence") or q.get("evidence") or []
            gold={by_dia[x.strip()] for x in ev if x.strip() in by_dia}
            if a.get("error_type")=="WRONG_GOLD" or not gold or any(x.strip() not in by_dia for x in ev):
                excluded+=1;continue
            eligible[q["category"]].append((qi,q,gold))
        chosen=list(eligible[1])
        rng=random.Random(20270101+ci)
        for cat in sorted(eligible):
            if cat!=1:
                chosen+=rng.sample(eligible[cat],min(4,len(eligible[cat])))
        for qi,q,gold in sorted(chosen,key=lambda x:x[0]):
            query=q["question"]
            with _clock(FIXED_NOW):
                t=time.perf_counter(); base=native(query,200,scope="session"); base_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter(); union,order,details=index.query(query,base); aux_ms=(time.perf_counter()-t)*1000
                if any(len(hs)>200 or not {h.message.id for h in hs}<=set(index.byid)
                       for hs in (base,union,order)):
                    raise AssertionError("candidate budget/scope")
                arms=list(MODES); shift=qi%len(arms); arms=arms[shift:]+arms[:shift]
                for arm in arms:
                    hits=base if arm=="baseline" else union
                    def search(query2,k=None,*,scope=None):
                        if query2!=query or k!=200 or scope!="session":
                            raise ValueError("unexpected scope, query, or candidate limit")
                        return hits
                    mem.search_hits=search
                    if arm=="topic_coverage":
                        def packing(hs,log):
                            if [h.message.id for h in hs]!=[h.message.id for h in hits]:
                                raise AssertionError("unexpected candidate order")
                            return [h.message for h in order]
                        mem._packing_order=packing
                    else:
                        mem._packing_order=native_pack
                    t=time.perf_counter()
                    with memoized_lines(mem):
                        ctx=mem.build_context(query)
                    pack_ms=(time.perf_counter()-t)*1000
                    got={h.message.id for h in hits}
                    packed={e.ref for e in ctx.log if e.action in ("retrieved","added") and isinstance(e.ref,int)}
                    if not (got|packed)<=set(index.byid) or ctx.tokens_used>4000:
                        raise AssertionError("context budget/scope")
                    rows.append(dict(qid=f"{ci}-{qi}",group=ci,category=CATEGORIES[q["category"]],
                        arm=arm,gold_n=len(gold),candidate_n=len(got&gold),packed_n=len(packed&gold),
                        tokens=ctx.tokens_used,base_ms=round(base_ms,4),
                        aux_ms=round(aux_ms,4) if arm!="baseline" else 0.,
                        cached_pack_ms=round(pack_ms,4),**details))
                mem.search_hits=native;mem._packing_order=native_pack
        dest=Path(out)/f"group-{ci}.json"
        dest.write_text(json.dumps({"rows":rows,"excluded_all_categories":excluded},indent=2)+"\n")
        return ci,len(rows),excluded
    finally:
        if hasattr(MODEL,"_mats"): MODEL._mats.clear()
        mem.close()

def metrics(rr):
    mean=lambda f: statistics.mean(f(r) for r in rr)
    return dict(n=len(rr),candidate_recall=100*mean(lambda r:r["candidate_n"]/r["gold_n"]),
                context_recall=100*mean(lambda r:r["packed_n"]/r["gold_n"]),
                complete=100*mean(lambda r:r["packed_n"]==r["gold_n"]),
                complete_n=sum(r["packed_n"]==r["gold_n"] for r in rr),
                at_least_one_candidate_missing=sum(r["candidate_n"]<r["gold_n"] and r["packed_n"]<r["gold_n"] for r in rr),
                complete_candidates_but_packing_miss=sum(r["candidate_n"]==r["gold_n"] and r["packed_n"]<r["gold_n"] for r in rr),
                tokens=mean(lambda r:r["tokens"]),active=mean(lambda r:r["active"]),
                novel=mean(lambda r:r["novel"]),aux_p50_ms=statistics.median(r["aux_ms"] for r in rr),
                cached_pack_p50_ms=statistics.median(r["cached_pack_ms"] for r in rr))

def paired(rr, arm, key):
    a={r["qid"]:r for r in rr if r["arm"]=="baseline"}
    b={r["qid"]:r for r in rr if r["arm"]==arm}
    assert a.keys()==b.keys()
    group=defaultdict(list)
    for q,x in a.items():
        y=b[q]
        d=(y["packed_n"]==y["gold_n"])-(x["packed_n"]==x["gold_n"]) if key=="complete" else ((y["packed_n"]-x["packed_n"])/x["gold_n"])
        group[x["group"]].append(d)
    xs=list(group.values()); delta=100*statistics.mean(d for g in xs for d in g)
    rng=random.Random(108)
    boot=sorted(100*statistics.mean(d for g in rng.choices(xs,k=len(xs)) for d in g) for _ in range(3000))
    return dict(delta_pp=delta,ci=[boot[75],boot[2924]],clusters=len(xs),
                gains=sum(b[q]["packed_n"]>a[q]["packed_n"] for q in a),
                losses=sum(b[q]["packed_n"]<a[q]["packed_n"] for q in a))

def summarize(out):
    groups=[json.loads(p.read_text()) for p in sorted(Path(out).glob("group-*.json"))]
    rows=[r for g in groups for r in g["rows"]]
    stats={}
    for split, rr in [("development",[r for r in rows if r["group"]<=2]),
                      ("heldout_conversations",[r for r in rows if r["group"]>=3])]:
        if not rr: continue
        stats[split]={}
        for cat, selected in [("multi-hop",[r for r in rr if r["category"]=="multi-hop"]),
                              ("controls",[r for r in rr if r["category"]!="multi-hop"])]:
            if not selected: continue
            stats[split][cat]={arm:metrics([r for r in selected if r["arm"]==arm]) for arm in MODES}
            stats[split][cat]["paired"]={arm:{key:paired(selected,arm,key) for key in ("recall","complete")} for arm in MODES[1:]}
    result=dict(groups=len(groups),rows=len(rows),api_cost_usd=0,
                budget_violations=0,scope_violations=0,statistics=stats)
    Path(out,"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--audit",required=True)
    p.add_argument("--model",required=True);p.add_argument("--out",required=True)
    p.add_argument("--groups",type=int,nargs="+",required=True);p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    assert sha(a.data)==DATA_HASH and sha(a.audit)==AUDIT_HASH
    assert all(sha(Path(a.model)/k)==v for k,v in MODEL_HASH.items())
    data=json.loads(Path(a.data).read_text()); audit={r["question_id"]:r for r in json.loads(Path(a.audit).read_text())}
    Path(a.out).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.model,)) as pool:
        fut=[pool.submit(run_group,(ci,data[ci],audit,a.out)) for ci in a.groups]
        for f in as_completed(fut): print("completed",f.result(),flush=True)
    summarize(a.out)
if __name__=="__main__":main()
