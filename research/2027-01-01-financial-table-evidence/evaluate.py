"""Private paired source-range scoring of frozen fixed vs table-aware blocks."""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
import warnings
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from nomem import ConflictConfig,Model2VecEmbedder,NoMem,OpenAICounter
from prepare import digest,read,write
HERE=Path(__file__).resolve().parent

def coords(ranges):
    return {(p,i) for p,a,b in ranges for i in range(a,b)}
def score(q,ids,byid):
    if not set(ids)<=byid.keys():raise AssertionError("foreign or unknown source id")
    pieces=[byid[i] for i in ids]
    pages={r[0] for b in pieces for r in b["ranges"]}
    # Compute union of source words once, not chunk-ID recall; duplicate
    # repeated header words cannot earn additional evidence credit.
    words=coords(r for b in pieces for r in b["ranges"])
    gold=[coords(ranges) for ranges in q["items"]]
    allwords=set().union(*gold) if gold else set()
    return dict(item_recall=sum(g<=words for g in gold)/len(gold) if gold else None,
          word_recall=len(allwords&words)/len(allwords) if allwords else None,
          complete=all(g<=words for g in gold) if gold else None,
          page_recall=len(pages&set(q["pages"]))/len(q["pages"]) if q["pages"] else None)

def packed(ctx):
    return {e.ref for e in ctx.log if e.action in ("retrieved","added") and isinstance(e.ref,int)}

def run_arm(doc,arm,counter,embedder):
    opts=dict(counter=counter,embedder=embedder,facts_ratio=0,annotate=False,
              conflicts=ConflictConfig(enabled=False),guard_memories=True,
              strict_budget=True,resolve_dates=False)
    archive=NoMem.deep_retrieval(max_tokens=4000,user_id="target",session_id="archive",**opts)
    rows=[]
    try:
        foreign=NoMem.deep_retrieval(max_tokens=4000,db=archive.store,user_id="foreign",session_id="archive",**opts)
        reader=NoMem.deep_retrieval(max_tokens=4000,db=archive.store,user_id="target",session_id="active",scope="user",**opts)
        blocks=doc[arm]
        # All pages indexed; never filter by query/evidence.
        byid={b["id"]:b for b in blocks}
        assert len(blocks)==len(byid) and blocks
        t=time.perf_counter(); native_map={}
        for j,b in enumerate(blocks):
            m=archive.add_user(b["text"],timestamp=1700000000+j)
            native_map[m.id]=b["id"]
        ingest_ms=1000*(time.perf_counter()-t)
        decoy=foreign.add_user(blocks[0]["text"],timestamp=1700000000)
        sample=doc["queries"][0]["text"]
        assert not reader.search_hits(sample,200,scope="session")
        assert not packed(reader.build_context(sample,scope="session"))
        for q in doc["queries"]:
            # Keep unresolved items in denominators for mapping census, but
            # do not score them as no-answer questions or retrieval failures.
            if not q["pages"] and not q["items"]:continue
            t=time.perf_counter()
            candidates=reader.search(q["text"],200,scope="user")
            search_ms=(time.perf_counter()-t)*1000
            t=time.perf_counter()
            ctx=reader.build_context(q["text"],scope="user")
            context_ms=(time.perf_counter()-t)*1000
            ids=[m.id for m in candidates]; selected=packed(ctx)
            assert len(ids)==len(set(ids))<=200
            assert (set(ids)|selected)<=native_map.keys()
            assert decoy.id not in (set(ids)|selected)
            assert ctx.tokens_used<=4000
            assert sum(counter.count_message(x["role"],x["content"]) for x in ctx.messages)==ctx.tokens_used
            cc=score(q,[native_map[i] for i in ids],byid)
            pp=score(q,[native_map[i] for i in selected],byid)
            rows.append(dict(qid=q["qid"],group=doc["group"],corpus_id=doc["corpus_id"],split=doc["split"],arm=arm,
                auto_exact=q["auto_exact"],gold=bool(q["items"]),items=len(q["items"]),
                candidate=cc,packed=pp,tokens=ctx.tokens_used,
                search_ms=search_ms,context_ms=context_ms,ingest_ms=ingest_ms,
                block_count=len(blocks),candidate_count=len(ids),packed_count=len(selected),
                first_query=not rows))
    finally:
        if embedder is not None and hasattr(embedder,"_mats"):embedder._mats.clear()
        archive.close()
    return rows

def summary(rows):
    pairs=defaultdict(dict)
    for r in rows:
        if r["arm"] in pairs[r["qid"]]:raise ValueError("duplicate result")
        pairs[r["qid"]][r["arm"]]=r
    if any(set(v)!={"baseline","layout"} for v in pairs.values()):raise ValueError("unpaired run")
    def avg(vals):return statistics.mean(vals) if vals else None
    def pct95(vals):
        return sorted(vals)[min(len(vals)-1,(95*len(vals)+99)//100-1)] if vals else None
    def subset(keys,kind):
        if not keys:return {"n":0}
        out={"n":len(keys),"companies":len({pairs[k]["baseline"]["group"] for k in keys})}
        for a in ("baseline","layout"):
            rr=[pairs[k][a] for k in keys]
            out[a]={f"{stage}_{metric}":avg([x[stage][metric] for x in rr if x[stage][metric] is not None])
                      for stage in ("candidate","packed") for metric in ("item_recall","word_recall","complete","page_recall")}
            out[a].update(mean_tokens=avg([x["tokens"] for x in rr]),
                 p50_context_ms=statistics.median(x["context_ms"] for x in rr),
                 p95_context_ms=pct95([x["context_ms"] for x in rr]),
                 p95_search_ms=pct95([x["search_ms"] for x in rr]),
                 candidate_full_packed_incomplete=sum(x["candidate"]["complete"] is True and x["packed"]["complete"] is False for x in rr))
        metric="page_recall" if kind=="page" else "item_recall"
        clusters=defaultdict(list)
        for k in keys:
            a,b=pairs[k]["baseline"],pairs[k]["layout"]
            if a["packed"][metric] is None or b["packed"][metric] is None:raise AssertionError("undefined paired metric")
            clusters[a["group"]].append(b["packed"][metric]-a["packed"][metric])
        d=[x for v in clusters.values() for x in v]
        rng=random.Random(20270101); gs=sorted(clusters)
        boot=sorted(avg([v for g in rng.choices(gs,k=len(gs)) for v in clusters[g]]) for _ in range(5000))
        out.update(metric=metric,delta=avg(d),cluster_ci95=[boot[125],boot[4874]] if len(gs)>1 else None,
                   improved=sum(x>0 for x in d),regressed=sum(x<0 for x in d),tied=sum(x==0 for x in d))
        return out
    gold=sorted(k for k,v in pairs.items() if v["baseline"]["gold"])
    exact=[k for k in gold if pairs[k]["baseline"]["auto_exact"]]
    pages=sorted(k for k,v in pairs.items() if v["baseline"]["packed"]["page_recall"] is not None)
    filings={}
    for arm in ("baseline","layout"):
        first=[r for r in rows if r["arm"]==arm and r["first_query"]]
        filings[arm]={"measured_filings":len(first),"total_ingest_ms":sum(r["ingest_ms"] for r in first),
                      "mean_blocks_per_measured_filing":avg([r["block_count"] for r in first])}
    return {"filings":filings,"anchored":subset(gold,"item"),"original_exact":subset(exact,"item"),
            "newly_adjudicated":subset([k for k in gold if k not in exact],"item"),
            "page_verified":subset(pages,"page"),"builds":len(rows),
            "scope_violations":0,"counted_budget_violations":0,"api_calls":0,"api_cost_usd":0}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--frozen",type=Path,required=True);p.add_argument("--split",choices=("dev","test"),required=True)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    os.umask(0o077)
    if ROOT in args.out.resolve().parents: p.error("private output must be outside Git checkout")
    manifest=json.loads((args.frozen/"manifest.json").read_text())
    data=args.frozen/(args.split+".jsonl")
    if digest(data)!=manifest[args.split+"_sha256"]:raise ValueError("frozen input mismatch")
    for f in ("layout","prepare"):
        if digest(HERE/(f+".py"))!=manifest[f+"_sha256"]:raise ValueError("source changed after freeze")
    pins=json.loads((HERE/"pinned_artifacts.json").read_text())
    for f,(size,h) in pins["potion"].items():
        fp=args.model/f
        if fp.stat().st_size!=size or digest(fp)!=h:raise ValueError("model artifact mismatch")
    for package in ("model2vec","tiktoken","tokenizers","numpy"):
        if importlib.metadata.version(package)!=pins["dependencies"][package]:
            raise ValueError(f"version mismatch: {package}; use original PR102 environment")
    cache=Path(os.environ["TIKTOKEN_CACHE_DIR"])
    key=hashlib.sha1(b"https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken").hexdigest()
    if digest(cache/key)!="446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d":
        raise ValueError("missing or changed local tokenizer cache")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    counter=OpenAICounter("gpt-4o")
    assert counter.signature()=="OpenAICounter(encoding=o200k_base)"
    warnings.filterwarnings("error",message="embedder failed, message.*",category=RuntimeWarning)
    model=Model2VecEmbedder(str(args.model))
    args.out.mkdir(parents=True,exist_ok=False)
    docs=read(data);rows=[]
    with (args.out/"rows.jsonl").open("w") as f:
        for j,doc in enumerate(docs):
            arms=["baseline","layout"] if j%2==0 else ["layout","baseline"]
            for arm in arms:
                batch=run_arm(doc,arm,counter,model)
                for r in batch:f.write(json.dumps(r)+"\n")
                f.flush();rows.extend(batch)
            print(f"{args.split}: {j+1}/{len(docs)} filings",flush=True)
    s=summary(rows)
    s.update(split=args.split,input_sha256=digest(data),reviews_sha256=manifest["reviews_sha256"],
      policy_sha256=manifest["layout_sha256"],evaluator_sha256=digest(Path(__file__)),
      mapping_census=manifest["adjudication"],source_census=manifest["counts"],counter=counter.signature(),
      total_unique_questions=sum(len(d["queries"]) for d in docs),
      total_documents=len(docs),native_searches_per_scored_query=2,budget=4000)
    if args.split=="test":
        a=s["anchored"]
        enough=a.get("n",0)>=12 and a.get("companies",0)>=6
        interval=a.get("cluster_ci95")
        delta=a.get("delta")
        ratio=(a["layout"]["p95_context_ms"]/a["baseline"]["p95_context_ms"]) if a.get("n") else None
        checks={"mapping":enough,"improvement":delta is not None and delta>=.05 and bool(interval and interval[0]>0),
                "complete_non_regression":bool(a.get("n") and a["layout"]["packed_complete"]>=a["baseline"]["packed_complete"]),
                "latency":ratio is not None and ratio<=1.25,"budget_and_scope":s["scope_violations"]==s["counted_budget_violations"]==0}
        s["promotion_gate"]={"checks":checks,"p95_ratio":ratio,"passed":all(checks.values()),
                            "requires_independent_review_and_larger_fresh_cohort":True}
    write(args.out/"summary.json",s);print(json.dumps(s,indent=2))
if __name__=="__main__":main()
