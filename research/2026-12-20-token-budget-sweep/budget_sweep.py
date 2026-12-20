#!/usr/bin/env python3
"""Reproducible, free budget sweep. Run from NoMem checkout.
python budget_sweep.py --dataset locomo --output locomo.jsonl [--model /path/to/potion-base-8M]
"""
import argparse, json, os, random, statistics, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from contextlib import nullcontext
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "benchmarks"))
from nomem import NoMem, ApproxCounter, Model2VecEmbedder
import locomo_bench as loc
import longmemeval_bench as lme

BUDGETS = (250,500,1000,2000,4000,8000)
MODEL = None
EMBED = None
DATASET = None
DATA = None

def init(model, dataset):
    global MODEL, EMBED, DATASET
    MODEL, DATASET = model, dataset
    if model:
        EMBED = Model2VecEmbedder(model)
        assert len(EMBED.encode(["health check"])[0]) > 0

def measure(mem, q, evidence, key, category):
    gold_ids = {m.id for m in evidence}
    # Cache date expansions only for scoring; NoMem executes its full real path independently.
    evidence_text = [(m.content, m.dated_content) for m in evidence]
    start = time.perf_counter()
    hits = mem.search(q, 100)
    search_ms = (time.perf_counter() - start) * 1000
    rank = [h.id for h in hits]
    pack_lines = []
    for h in hits:
        if DATASET == "locomo":
            stamp = datetime.fromtimestamp(h.created_at).strftime("%-d %B %Y, %-I:%M %p")
            line = f"[{stamp}] {h.dated_content}"
        else:
            stamp = datetime.fromtimestamp(h.created_at).strftime("%Y/%m/%d (%a) %H:%M")
            line = f"[{stamp}] {h.role}: {h.dated_content}"
        pack_lines.append((h.id, mem.counter.count(line)+1, line))
    order = list(BUDGETS)
    random.Random(str(key)).shuffle(order)
    out = []
    def row(method,b,ctx,used,ids,ms,usage=None):
        found = sum(bool(a in ctx or d in ctx) for a,d in evidence_text)
        return {"qid":key,"category":category,"budget":b,"method":method,"gold":len(evidence),
                "found":found, "direct_id_found":len(gold_ids & ids),
                "recall":found/len(evidence),"any":int(found>0),"all":int(found==len(evidence)),
                "tokens":used,"latency_ms":ms,"search_ms":search_ms,
                "r5":len(gold_ids & set(rank[:5]))/len(gold_ids),
                "r100":len(gold_ids & set(rank))/len(gold_ids),
                "retrieved_tokens":usage.get("retrieved",0) if usage else None,
                "recent_tokens":usage.get("recent",0) if usage else None,
                "facts_tokens":usage.get("facts",0) if usage else None,
                "overflow":used>b}
    for budget in order:
        mem.max_tokens = budget
        start = time.perf_counter()
        res = mem.build_context(query=q)
        ms = (time.perf_counter() - start)*1000
        ids={e.ref for e in res.log if e.action in ("retrieved","added")}
        out.append(row("build_context",budget,res.text,res.tokens_used,ids,ms,res.usage()))
        start = time.perf_counter()
        used=0; lines=[]; chosen=set()
        for mid,cost,line in pack_lines:
            if used+cost<=budget:
                chosen.add(mid); lines.append(line); used+=cost
        txt="\n".join(lines)
        # Search is cached for the sweep, but report search plus packing time; date-rendering
        # prepared above is not measured in packed-search timing, so this is approximate.
        out.append(row("packed_search",budget,txt,used,chosen,search_ms+(time.perf_counter()-start)*1000))
    return out

def work(task):
    # Each task owns its NoMem store. No network, no LLM.
    i, obj = task
    start=time.perf_counter()
    mem=NoMem(max_tokens=1000,counter=ApproxCounter(),session_id=str(i),embedder=EMBED)
    rows=[]
    if DATASET == "locomo":
        by_dia,_=loc.ingest(mem,obj["conversation"])
        for j, qa in enumerate(obj["qa"]):
            cat=qa.get("category")
            if cat not in loc.CATEGORIES: continue
            ev=[by_dia[e] for e in qa.get("evidence",[]) if e in by_dia]
            if not ev: continue
            rows.extend(measure(mem,qa["question"],ev,f"{i}-{j}",loc.CATEGORIES[cat]))
    else:
        _,ev,_=lme.ingest(mem,obj)
        if ev:
            with lme._clock(lme._parse_date(obj["question_date"])):
                rows=measure(mem,obj["question"],ev,obj["question_id"],obj["question_type"])
    if EMBED:
        assert mem.store.count_vectors(mem.user_id,mem.session_id)==mem.message_count(), "Missing vectors"
    mem.close()
    return i,rows,time.perf_counter()-start

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["locomo","lme"],required=True)
    p.add_argument("--model")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    data=json.loads((loc.DEFAULT_DATA if a.dataset=="locomo" else lme.DEFAULT_DATA).read_text())
    if a.dataset=="lme": data=lme.select(data,a.limit)
    elif a.limit: data=data[:a.limit]
    t0=time.perf_counter()
    print("starting",a.dataset,"model",a.model or "rules only",len(data),"tasks",flush=True)
    with a.output.open("w") as f, ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.model,a.dataset)) as pool:
        for n,(i,rows,elapsed) in enumerate(pool.map(work,enumerate(data),chunksize=1)):
            for r in rows: f.write(json.dumps(r)+"\n")
            f.flush()
            if a.dataset=="locomo" or (n+1)%10==0:
                print(n+1,"/",len(data),"task secs",round(elapsed,2),"elapsed",round(time.perf_counter()-t0,2),flush=True)
    print("finished",round(time.perf_counter()-t0,2),flush=True)
