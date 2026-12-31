"""Paired native latency and strict output parity on pinned LoCoMo data."""
import argparse, hashlib, json, random, statistics, sys, time
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"benchmarks")]
from nomem import NoMem, ApproxCounter, ScriptCounter, Model2VecEmbedder
from qa_bench import _turns,_questions,CATEGORIES
from locomo_text import turn_caption
from cache import memoized

MODES=("native","lines","counts","combined")

def fingerprint(ctx):
    return (ctx.text,ctx.messages,ctx.tokens_used,ctx.max_tokens,ctx.log)

def run_one(mem,q,mode):
    t=time.perf_counter()
    with memoized(mem,mode) as caches:
        ctx=mem.build_context(q)
    ms=1000*(time.perf_counter()-t)
    return ctx,ms,{k:v.stats() for k,v in caches.items()}

def pairs(mem,q,gold,seq):
    order=MODES[seq%len(MODES):]+MODES[:seq%len(MODES)]
    # Warm one native search outside the timing; all arms are standalone builds.
    mem.search_hits(q,200)
    rr={}
    for mode in order:
        ctx,ms,stats=run_one(mem,q,mode)
        assert ctx.tokens_used<=mem.max_tokens
        packed={l.ref for l in ctx.log if l.action in {"retrieved","added"} and isinstance(l.ref,int)}
        rr[mode]=(ctx,{"mode":mode,"context_ms":ms,"tokens":ctx.tokens_used,"packed_n":len(gold&packed),"gold_n":len(gold),"cache":stats})
    for mode in MODES[1:]:
        if fingerprint(rr["native"][0])!=fingerprint(rr[mode][0]):
            raise AssertionError(f"parity failure {mode}")
    return [v[1] for v in rr.values()]

def summary(rows):
    out={}
    for mode in MODES:
        x=[r for r in rows if r["mode"]==mode]
        times=sorted(r["context_ms"] for r in x)
        out[mode]={"n":len(x),"p50_ms":statistics.median(times),
            "p95_ms":times[int(.95*(len(times)-1)+.5)],
            "mean_ms":statistics.mean(times),
            "total_ms":sum(times),
            "mean_tokens":statistics.mean(r["tokens"] for r in x),
            "mean_evidence_recall":statistics.mean(r["packed_n"]/r["gold_n"] for r in x if r["gold_n"]),
            "cache_hits":{k:sum(r["cache"][k]["hits"] for r in x) for k in ("lines","counts")},
            "cache_misses":{k:sum(r["cache"][k]["misses"] for r in x) for k in ("lines","counts")},
            "cache_evictions":{k:sum(r["cache"][k]["evictions"] for r in x) for k in ("lines","counts")},
            "max_peak_chars":{k:max(r["cache"][k]["peak_chars"] for r in x) for k in ("lines","counts")}}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--counter",choices=["approx","script"],default="approx")
    p.add_argument("--groups",type=int,default=10)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    data=json.loads(a.data.read_text())
    emb=Model2VecEmbedder(str(a.model))
    rows=[]
    for ci,sample in enumerate(data[:a.groups]):
        mem=NoMem.deep_retrieval(counter=ApproxCounter() if a.counter=="approx" else ScriptCounter(),
            session_id=f"conv{ci}",embedder=emb,guard_memories=True)
        dia={}
        try:
            for _,ts,i,t in _turns(sample["conversation"]):
                m=mem.add("user",f"{t['speaker']}: {t['text']}",timestamp=ts+i*30,caption=turn_caption(t))
                dia[t["dia_id"]]=m.id
            # Independent category-stratified latency sample. Gold only for reporting.
            rng=random.Random(2026123101+ci)
            chosen=[]
            for cat in (1,2,3,4):
                candidates=[(qi,q) for qi,q in _questions(sample) if q["category"]==cat
                            and any(d.strip() in dia for d in q.get("evidence",[]))]
                if candidates: chosen.append(rng.choice(candidates))
            for qi,q in chosen:
                gold={dia[d.strip()] for d in q.get("evidence",[]) if d.strip() in dia}
                for r in pairs(mem,q["question"],gold,qi):
                    r.update(group=ci,qid=f"{ci}-{qi}",category=CATEGORIES[q["category"]])
                    rows.append(r)
                (a.out/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
                print(f"parity pass {ci}-{qi} {CATEGORIES[q['category']]}",flush=True)
        finally:
            mem.close()
            if hasattr(emb,"_mats"): emb._mats.clear()
    result={"source_sha256":hashlib.sha256(a.data.read_bytes()).hexdigest(),
            "counter":a.counter,"q_count":len(rows)//4,"parity_comparisons":len(rows)//4*3,
            "api_calls":0,"api_cost_usd":0,"metrics":summary(rows)}
    (a.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
