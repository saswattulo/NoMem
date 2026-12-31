"""Run all predefined arms on a fixed paired sample, plus corrected full LoCoMo baseline audit."""
import argparse,gzip,json,math,random,statistics,sys,time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
from matrix import ROOT,MODES,EXTRA_MODES,Plan,BridgeIndex
from nomem import NoMem,ApproxCounter,RetrievalConfig
from nomem.embed import Model2VecEmbedder
from qa_bench import _turns,_questions,CATEGORIES
from locomo_text import turn_caption
from longmemeval_bench import _clock,_parse_date,select

MODEL=None
OLD_QIDS=set()
FIXED_NOW=datetime(2026,12,31,11,0,tzinfo=timezone.utc).timestamp()
def init(model):
    global MODEL
    MODEL=Model2VecEmbedder(model)

def newmem(session,guard=True):
    return NoMem.deep_retrieval(counter=ApproxCounter(),session_id=session,
        retrieval=RetrievalConfig(pool=200),embedder=MODEL,guard_memories=guard)

def each_plan(plan,group,cat,modes,sample,seq,session_of=None,gold_sessions=None):
    rows=[]
    arms=list(modes) if sample else ["baseline"]
    arms=arms[seq%len(arms):]+arms[:seq%len(arms)]
    for mode in arms:
        row=plan.measure(mode,session_of,gold_sessions)
        row.update(qid=plan.qid,group=group,category=cat,sample=sample)
        rows.append(row)
    return rows

def loco(args):
    ci,sample,audit,sample_ids,modes,full,limit,folder=args
    mem=newmem(f"conv{ci}");messages=[];by_dia={}
    for _,ts,i,t in _turns(sample["conversation"]):
        m=mem.add("user",f"{t['speaker']}: {t['text']}",timestamp=ts+i*30,caption=turn_caption(t))
        messages.append(m);by_dia[t["dia_id"]]=m.id
    index=BridgeIndex(messages);rows=[];skipped=0;seen=0
    history_now=max(m.created_at for m in messages)
    path=Path(folder)/f"group_{ci:03d}.jsonl"
    path.unlink(missing_ok=True)
    with path.open("w") as checkpoint,_clock(FIXED_NOW):
        for qi,qa in _questions(sample):
            qid=f"{ci}-{qi}";a=audit.get(f"locomo_{ci}_qa{qi}",{})
            if a.get("error_type")=="WRONG_GOLD":skipped+=1;continue
            gold={by_dia[d.strip()] for d in (a.get("correct_evidence") or qa.get("evidence",[])) if d.strip() in by_dia}
            if not gold:skipped+=1;continue
            sampled=qid in sample_ids
            if not sampled and not full:continue
            plan=Plan(mem,index,messages,qa["question"],FIXED_NOW,history_now,gold,qid)
            result=each_plan(plan,ci,CATEGORIES[qa["category"]],modes,sampled,qi)
            rows+=result
            checkpoint.write("".join(json.dumps(r)+"\n" for r in result));checkpoint.flush()
            seen+=1
            if limit and seen>=limit:break
    mem.close()
    return ci,rows,dict(messages=len(messages),questions=seen,sample_questions=sum(r["sample"] and r["mode"]=="baseline" for r in rows),skipped=skipped)

def lme(args):
    ix,item,modes,folder=args; qid=item["question_id"]
    mem=newmem(qid,guard=False);messages=[];gold=set();session_of={}
    for sid,date,turns in zip(item["haystack_session_ids"],item["haystack_dates"],item["haystack_sessions"]):
        ts=_parse_date(date)
        for i,t in enumerate(turns):
            m=mem.add(t["role"],t["content"],timestamp=ts+i*30)
            messages.append(m);session_of[m.id]=sid
            if t.get("has_answer"):gold.add(m.id)
    now=_parse_date(item["question_date"]);rows=[]
    if gold:
        with _clock(now):
            plan=Plan(mem,BridgeIndex(messages),messages,item["question"],now,now,gold,qid)
            rows=each_plan(plan,ix,item["question_type"],modes,True,ix,session_of,set(item["answer_session_ids"]))
    mem.close()
    (Path(folder)/f"group_{ix:03d}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    return ix,rows,dict(messages=len(messages),questions=int(bool(rows)),sample_questions=int(bool(rows)))

def quantile(xs,p):
    xs=sorted(xs);return xs[min(len(xs)-1,round(p*(len(xs)-1)))]
def metrics(rows):
    groups=defaultdict(list)
    for row in rows:
        if row["sample"]:
            groups[(row["mode"],"all","all")].append(row)
            groups[(row["mode"],row["category"],"all")].append(row)
            groups[(row["mode"],"all","even" if row["group"]%2==0 else "odd")].append(row)
            groups[(row["mode"],row["category"],"even" if row["group"]%2==0 else "odd")].append(row)
        if row["mode"]=="baseline":
            groups[("baseline_full","all","all")].append(row)
            groups[("baseline_full",row["category"],"all")].append(row)
    out={}
    for (mode,cat,split),rr in groups.items():
        key=f"{mode}/{cat}/{split}"
        d={"n":len(rr),"groups":len({r["group"] for r in rr})}
        for field in ("r5_n","r20_n","r200_n","pack_n","retrieved_packed_n"):
            d[field]=100*statistics.mean(r[field]/r["gold_n"] for r in rr)
        d["all_pack"]=100*statistics.mean(r["pack_n"]==r["gold_n"] for r in rr)
        d["all_r200"]=100*statistics.mean(r["r200_n"]==r["gold_n"] for r in rr)
        d["pooled_pack"]=100*sum(r["pack_n"] for r in rr)/sum(r["gold_n"] for r in rr)
        for field in ("tokens","budget","calls","search_ms","cached_pack_ms"):
            d[field]=statistics.mean(r[field] for r in rr)
            if field in ("search_ms","cached_pack_ms"):d[field+"_p95"]=quantile([r[field] for r in rr],.95)
        d["max_tokens"]=max(r["tokens"] for r in rr)
        d["budget_violations"]=sum(r["tokens"]>r["budget"] for r in rr)
        d["link_coverage"]=sum(r["links_both"] for r in rr)/max(1,sum(r["links_total"] for r in rr))
        if "session_gold_n" in rr[0]:d["session_r5"]=100*statistics.mean(r["session_r5_n"]/r["session_gold_n"] for r in rr)
        out[key]=d
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True,choices=["locomo","lme"])
    p.add_argument("--data",required=True);p.add_argument("--audit")
    p.add_argument("--old-rows",required=True)
    p.add_argument("--model",required=True);p.add_argument("--out",required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--modes",nargs="+",choices=MODES+EXTRA_MODES,default=list(MODES))
    p.add_argument("--full-baseline",action="store_true")
    p.add_argument("--all-contexts",action="store_true",help="all eligible questions receive all arms")
    p.add_argument("--split",choices=["all","even","odd"],default="all")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--limit-q",type=int,default=0)
    p.add_argument("--validation-per-category",type=int,default=0)
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    data=json.load(open(a.data))
    old=[json.loads(line) for line in gzip.open(a.old_rows,"rt") if line.strip()]
    if a.dataset=="locomo":
        audit={x["question_id"]:x for x in json.load(open(a.audit))}
        sample_ids={r["qid"] for r in old if r["mode"]=="baseline" and "packed_n" in r}
        if a.validation_per_category:
            previous=sample_ids
            sample_ids=set()
            for ci,s in enumerate(data):
                rng=random.Random(20270101+ci)
                dia={t["dia_id"] for _,_,_,t in _turns(s["conversation"])}
                for cat in sorted(CATEGORIES):
                    eligible=[]
                    for qi,qa in _questions(s):
                        qid=f"{ci}-{qi}"
                        ax=audit.get(f"locomo_{ci}_qa{qi}",{})
                        ev=ax.get("correct_evidence") or qa.get("evidence",[])
                        if qid in previous or qa["category"]!=cat or ax.get("error_type")=="WRONG_GOLD" or not any(d.strip() in dia for d in ev):continue
                        eligible.append(qid)
                    sample_ids.update(rng.sample(eligible,min(a.validation_per_category,len(eligible))))
        elif a.all_contexts:
            sample_ids={f"{ci}-{qi}" for ci,s in enumerate(data) for qi,_ in _questions(s)}
        tasks=[(ci,s,audit,sample_ids,a.modes,a.full_baseline,a.limit_q,str(out)) for ci,s in enumerate(data)
               if a.split=="all" or (ci%2==0)==(a.split=="even")]
        if a.limit:tasks=tasks[:a.limit]
        fn=loco
    else:
        # Disjoint from experiment 1: choose a deterministic even spread from
        # all answerable LME questions not seen in the 24-item pilot.
        prior={r["qid"] for r in old}
        candidates=[x for x in data if not x["question_id"].endswith("_abs") and x["question_id"] not in prior]
        n=a.limit or 40
        items=[candidates[int(i*len(candidates)/n)] for i in range(n)]
        tasks=[(ix,s,a.modes,str(out)) for ix,s in enumerate(items)]
        fn=lme
    start=time.monotonic();rows=[];meta={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.model,)) as pool:
        fs=[pool.submit(fn,t) for t in tasks]
        for f in as_completed(fs):
            idx,rr,m=f.result();rows+=rr;meta[str(idx)]=m
            print(f"completed {len(meta)}/{len(tasks)} group={idx} {m} elapsed={time.monotonic()-start:.1f}s",flush=True)
    rows.sort(key=lambda r:(str(r["qid"]),r["mode"]))
    (out/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    summary=dict(dataset=a.dataset,seconds=time.monotonic()-start,modes=a.modes,groups=meta,metrics=metrics(rows))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(f"COMPLETE: {len(rows)} numeric rows",flush=True)
if __name__=="__main__":main()
