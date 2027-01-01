"""Prepare canonical category-1 reader inputs privately, without API calls."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

from run import (ROOT, DATA_HASH, AUDIT_HASH, MODEL_HASH, sha, FIXED_NOW,
                 NoMem, ApproxCounter, RetrievalConfig, Model2VecEmbedder,
                 TopicIndex, _clock, _turns, _questions, turn_caption, memoized_lines)
import qa_bench as qa

MODES=("baseline","subject_union")
def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def build(ci,sample,model,audit):
    mem=NoMem(max_tokens=4000,counter=ApproxCounter(),guard_memories=False,session_id=f"conv{ci}",
              retrieval_top_k=200,retrieval=RetrievalConfig(pool=200),archival_ratio="auto",embedder=model)
    messages=[];by_dia={};rows=[];parity=0
    try:
        for _,ts,i,t in _turns(sample["conversation"]):
            m=mem.add("user",f"{t['speaker']}: {t['text']}",timestamp=ts+i*30,caption=turn_caption(t))
            messages.append(m);by_dia[t["dia_id"]]=m.id
        index=TopicIndex(messages,model)
        native=mem.search_hits
        for qi,q in _questions(sample):
            if q["category"]!=1: continue
            query=q["question"]; flag=audit.get(f"locomo_{ci}_qa{qi}",{})
            ev=flag.get("correct_evidence") or q.get("evidence") or []
            gold={by_dia[x.strip()] for x in ev if x.strip() in by_dia}
            supported=bool(gold) and flag.get("error_type")!="WRONG_GOLD" and all(x.strip() in by_dia for x in ev)
            first=not rows
            with _clock(FIXED_NOW):
                t=time.perf_counter()
                base=native(query,200,scope="session")
                base_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter()
                union,_,_=index.query(query,base)
                aux_ms=(time.perf_counter()-t)*1000
                for mode in (MODES if qi%2==0 else MODES[::-1]):
                    hs=base if mode=="baseline" else union
                    def search(q2,k=None,*,scope=None):
                        if q2!=query or k!=200 or scope!="session": raise ValueError("unexpected retrieval scope")
                        return hs
                    mem.search_hits=search
                    t=time.perf_counter()
                    with memoized_lines(mem):
                        ctx=mem.build_context(query)
                    elapsed=(time.perf_counter()-t)*1000+base_ms+(aux_ms if mode=="subject_union" else 0)
                    if first:
                        plain=mem.build_context(query)
                        assert (plain.text,plain.messages,plain.tokens_used,plain.log)==(ctx.text,ctx.messages,ctx.tokens_used,ctx.log)
                        parity+=1
                    ids={h.message.id for h in hs}
                    packed={e.ref for e in ctx.log if e.action in ("retrieved","added") and isinstance(e.ref,int)}
                    if len(hs)>200 or not (ids|packed)<=set(by_dia.values()) or ctx.tokens_used>4000:
                        raise AssertionError("budget/scope violation")
                    rows.append(dict(system=mode,conv=ci,qid=f"{ci}-{qi}",category="multi-hop",
                        question=query,gold=str(q["answer"]),context=ctx.text,budget=4000,
                        context_tokens=ctx.tokens_used,context_sha256=digest(ctx.text),
                        retrieval_ms=elapsed,search_calls=1,gold_n=len(gold) if supported else None,
                        retrieved_n=len(gold&ids) if supported else None,packed_n=len(gold&packed) if supported else None,
                        audit_flag=flag.get("error_type"),evidence_source="audited"))
                mem.search_hits=native
        return rows,parity
    finally:
        if hasattr(model,"_mats"):model._mats.clear()
        mem.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True);p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if sha(a.data)!=DATA_HASH or sha(a.audit)!=AUDIT_HASH or any(sha(a.model_dir/k)!=v for k,v in MODEL_HASH.items()):
        raise ValueError("artifact hash mismatch")
    os.umask(0o077)
    a.out.mkdir(parents=True,exist_ok=False)
    dataset=json.loads(a.data.read_text());audit={r["question_id"]:r for r in json.loads(a.audit.read_text())}
    model=Model2VecEmbedder(str(a.model_dir));rows=[];parity=0
    path=a.out/"contexts.private.jsonl"
    with path.open("w") as f:
        for ci,s in enumerate(dataset):
            rr,checks=build(ci,s,model,audit);rows+=rr;parity+=checks
            for r in rr: f.write(json.dumps(r,ensure_ascii=False)+"\n")
            f.flush()
            print("prepared",ci,len(rr),flush=True)
    expected=sum(q["category"]==1 for s in dataset for _,q in _questions(s))
    assert len(rows)==2*expected and len({(r["qid"],r["system"]) for r in rows})==len(rows)
    assert expected==282
    meta=dict(cohort=expected,arms=list(MODES),budget=4000,pool=200,guard_memories=False,counter=ApproxCounter().signature(),
              data_sha256=DATA_HASH,audit_sha256=AUDIT_HASH,model_files=MODEL_HASH,model2vec_version=importlib.metadata.version("model2vec"),
              answer_prompt_sha256=digest(qa.ANSWER_PROMPT),judge_prompt_sha256=digest(qa.JUDGE_PROMPT),
              contexts_sha256=sha(path),cache_parity_checks=parity,latency="cached research assembly + separate rank time, not native latency")
    (a.out/"contexts-manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta,indent=2),flush=True)
if __name__=="__main__": main()
