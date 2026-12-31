"""Paired, no-LLM evidence benchmark; run from the NoMem checkout.

No raw text, model outputs, or answer labels are saved; only per-question
metrics and dataset IDs. Native NoMem context assembly is unchanged.
"""
import argparse, json, random, statistics, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from nomem import NoMem, ApproxCounter
from nomem.embed import Model2VecEmbedder
from nomem.retrieval import RetrievalConfig
from qa_bench import _turns, _questions, CATEGORIES
from locomo_text import turn_caption
from longmemeval_bench import _clock, _parse_date, select
from iterative import BridgeIndex, IterativeSearch, MODES

MODEL = None
BUDGET = 4000
K = 200
def init(model):
    global MODEL
    MODEL = Model2VecEmbedder(model) if model != "none" else None

def newmem(session, guard=True):
    # Matches shipped 4K/K200/auto archival research; no API calls.
    return NoMem.deep_retrieval(max_tokens=BUDGET, counter=ApproxCounter(),
        session_id=session, retrieval=RetrievalConfig(pool=K),
        embedder=MODEL, guard_memories=guard)

def run_modes(mem, wrapper, q, gold, qid, category, group, modes, seq, gold_sessions=None, session_of=None, do_context=True):
    if not gold:
        return []
    rows = []
    # Rotate arm order deterministically so the baseline is not always cold.
    ordered = modes[seq % len(modes):] + modes[:seq % len(modes)]
    for mode in ordered:
        wrapper.mode = mode
        t = time.perf_counter()
        hits = mem.search_hits(q, K)
        search_ms = (time.perf_counter()-t)*1000
        calls = wrapper.calls
        ids = [h.message.id for h in hits]
        assert len(ids) == len(set(ids)) <= K
        assert all(h.message.id in wrapper.index.phrases for h in hits)
        row = dict(qid=qid, category=category, group=group, mode=mode,
            gold_n=len(gold), retrieved_n=len(set(ids)&gold),
            r5_n=len(set(ids[:5])&gold), r20_n=len(set(ids[:20])&gold),
            search_ms=round(search_ms,4), search_calls=calls, expansion_count=calls-1)
        if do_context:
            t = time.perf_counter()
            ctx = mem.build_context(query=q)
            build_ms = (time.perf_counter()-t)*1000
            # Native log IDs identify actual packed messages, avoiding substring
            # false positives (especially the empty-caption issue in prior audit).
            packed = {l.ref for l in ctx.log if l.action in ("retrieved", "added") and isinstance(l.ref, int)}
            assert ctx.tokens_used <= BUDGET
            row.update(packed_n=len(packed&gold), retrieved_packed_n=len(set(ids)&packed&gold),
                context_ms=round(build_ms,4), tokens=ctx.tokens_used,
                context_calls=wrapper.calls, outside_r200_packed_n=len((packed-set(ids))&gold))
        if gold_sessions and session_of:
            sessions=list(dict.fromkeys(session_of[mid] for mid in ids))
            row.update(session_gold_n=len(gold_sessions),
                session_r5_n=len(set(sessions[:5])&gold_sessions))
        rows.append(row)
    return rows

def locomo(args):
    ci,sample,audit,modes,limit,context_per_category = args
    mem=newmem(f"conv{ci}")
    messages=[]; by_dia={}
    for _, base, i, turn in _turns(sample["conversation"]):
        m=mem.add("user", f"{turn['speaker']}: {turn['text']}", timestamp=base+i*30,
                  caption=turn_caption(turn))
        messages.append(m); by_dia[turn["dia_id"]]=m.id
    wrapper=IterativeSearch(mem.retriever.search,BridgeIndex(messages))
    mem.retriever.search=wrapper
    rows=[]; skipped=0; eligible=[]
    for qi,qa in _questions(sample):
        a=audit.get(f"locomo_{ci}_qa{qi}",{})
        if a.get("error_type")=="WRONG_GOLD":
            skipped+=1; continue
        evidence=a.get("correct_evidence") or qa.get("evidence",[])
        gold={by_dia[d.strip()] for d in evidence if d.strip() in by_dia}
        if not gold: skipped+=1; continue
        eligible.append((qi,qa,gold))
        if limit and len(eligible)>=limit: break
    context_ids={qi for qi,_,_ in eligible}
    if context_per_category:
        context_ids=set()
        rng=random.Random(20261231+ci)
        for cat in sorted(CATEGORIES):
            ids=[qi for qi,qa,_ in eligible if qa["category"]==cat]
            context_ids.update(rng.sample(ids,min(context_per_category,len(ids))))
    for qi,qa,gold in eligible:
        rows+=run_modes(mem,wrapper,qa["question"],gold,f"{ci}-{qi}",
            CATEGORIES[qa["category"]],ci,modes,qi,do_context=qi in context_ids)
    mem.close()
    return ci,rows,{"messages":len(messages),"skipped":skipped,"questions":len(eligible),
                    "context_questions":len(context_ids)}

def lme(args):
    ix,item,modes = args
    qid=item["question_id"]
    mem=newmem(qid,guard=False)  # same as native LongMemEval harness
    messages=[]; gold=set(); session_of={}
    for sid,date,turns in zip(item["haystack_session_ids"],item["haystack_dates"],item["haystack_sessions"]):
        base=_parse_date(date)
        for i,turn in enumerate(turns):
            m=mem.add(turn["role"],turn["content"],timestamp=base+i*30)
            messages.append(m); session_of[m.id]=sid
            if turn.get("has_answer"): gold.add(m.id)
    wrapper=IterativeSearch(mem.retriever.search,BridgeIndex(messages))
    mem.retriever.search=wrapper
    with _clock(_parse_date(item["question_date"])):
        rows=run_modes(mem,wrapper,item["question"],gold,qid,item["question_type"],
             ix,modes,ix,set(item["answer_session_ids"]),session_of)
    mem.close()
    return ix,rows,{"messages":len(messages),"questions":int(bool(rows)),"skipped":int(not rows)}

def percentile(xs,p):
    xs=sorted(xs)
    return xs[min(len(xs)-1, int((len(xs)-1)*p+.5))]

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r["mode"],"all")].append(r)
        groups[(r["mode"],r["category"])].append(r)
    out={}
    for (mode,cat), rr in groups.items():
        n=len(rr)
        def mean(key): return statistics.mean(r[key] for r in rr)
        def recall(key): return 100*statistics.mean(r[key]/r["gold_n"] for r in rr)
        def all_ev(key): return 100*statistics.mean(r[key]==r["gold_n"] for r in rr)
        d=dict(questions=n,evidence=sum(r["gold_n"] for r in rr),
               recall_at_5=recall("r5_n"),recall_at_20=recall("r20_n"),
               recall_at_200=recall("retrieved_n"),full_retrieval=all_ev("retrieved_n"),
               pooled_retrieval_recall=100*sum(r["retrieved_n"] for r in rr)/sum(r["gold_n"] for r in rr),
               search_p50_ms=percentile([r["search_ms"] for r in rr],.5),
               search_p95_ms=percentile([r["search_ms"] for r in rr],.95),
               mean_search_calls=mean("search_calls"),
               expansion_rate=100*statistics.mean(r["expansion_count"]>0 for r in rr))
        ctx=[r for r in rr if "packed_n" in r]
        d["context_questions"]=len(ctx)
        if ctx:
            d.update(context_recall=100*statistics.mean(r["packed_n"]/r["gold_n"] for r in ctx),
               full_context=100*statistics.mean(r["packed_n"]==r["gold_n"] for r in ctx),
               pooled_context_recall=100*sum(r["packed_n"] for r in ctx)/sum(r["gold_n"] for r in ctx),
               context_p50_ms=percentile([r["context_ms"] for r in ctx],.5),
               context_p95_ms=percentile([r["context_ms"] for r in ctx],.95),
               mean_tokens=statistics.mean(r["tokens"] for r in ctx),
               max_tokens=max(r["tokens"] for r in ctx))
        if "session_gold_n" in rr[0]:
            d["session_r5"]=100*statistics.mean(r["session_r5_n"]/r["session_gold_n"] for r in rr)
        out.setdefault(mode,{})[cat]=d
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["locomo","lme"],required=True)
    p.add_argument("--data",required=True); p.add_argument("--audit")
    p.add_argument("--model",required=True); p.add_argument("--out",required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--limit",type=int,default=0,help="limit conversation groups or LME items")
    p.add_argument("--limit-q",type=int,default=0)
    p.add_argument("--context-per-category",type=int,default=0,help="stratified LoCoMo context subset per category per conversation; 0 all")
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    data=json.load(open(a.data)); audit={}
    if a.audit: audit={x["question_id"]:x for x in json.load(open(a.audit))}
    if a.dataset=="locomo":
        tasks=[(ci,s,audit,a.modes,a.limit_q,a.context_per_category) for ci,s in enumerate(data)]
        if a.limit: tasks=tasks[:a.limit]
        fn=locomo
    else:
        tasks=[(ix,s,a.modes) for ix,s in enumerate(select(data,a.limit or None))]
        fn=lme
    start=time.monotonic()
    rows=[]; meta={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.model,)) as pool:
        futures={pool.submit(fn,t):t[0] for t in tasks}
        for f in as_completed(futures):
            idx,rr,m=f.result()
            rows+=rr;meta[str(idx)]=m
            # Atomic per-group checkpoint.
            tmp=out/f"group_{idx:03d}.tmp"
            tmp.write_text(json.dumps({"rows":rr,"meta":m}))
            tmp.replace(out/f"group_{idx:03d}.json")
            print(f"completed {len(meta)}/{len(tasks)} group={idx} {m} elapsed={time.monotonic()-start:.1f}s",flush=True)
    rows.sort(key=lambda r:(str(r["qid"]),r["mode"]))
    (out/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    summary=dict(dataset=a.dataset,budget=BUDGET,k=K,model=a.model,modes=a.modes,
        seconds=time.monotonic()-start,workers=a.workers,context_per_category=a.context_per_category,groups=meta,metrics=summarize(rows))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary["metrics"],indent=2),flush=True)

if __name__=="__main__": main()
