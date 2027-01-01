"""Private PR102 source documents, exact local tokenizer, native line cache parity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from nomem import ConflictConfig,Model2VecEmbedder,NoMem
from service_bench import counter_for
PIN={
 "finance-dev.jsonl":"e29d152530453b84d033df67aa7708f5d08aa6bc253aeb39ed44af9286f6ee43",
 "finance-test.jsonl":"ad554c52b5c52bb21a994b8a90cae9f652299238f4cda4d983ae7a86dc10a455",
 "config.json":"2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553",
 "model.safetensors":"f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
 "modules.json":"a68dcbed0429dcdd5bfdca92b0b03cc30d09122c0a3fcf4758787d4b244e45b2",
 "tokenizer.json":"e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
 "tokenizer_config.json":"6725995e3ab3039857ff5bd99178a7cdf42863abb04449e7bb31feb1f55fe567",
}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fp(ctx):return ctx.text,ctx.messages,ctx.tokens_used,ctx.max_tokens,ctx.log
def pct95(ts):return sorted(ts)[(95*len(ts)+99)//100-1]

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); os.umask(0o077)
    for name,h in PIN.items():
        f=(a.root if name.startswith("finance-") else a.model)/name
        if digest(f)!=h:raise ValueError(f"pinned input mismatch: {name}")
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    counter=counter_for("exact"); model=Model2VecEmbedder(str(a.model))
    selected=[]
    for name in ("finance-dev.jsonl","finance-test.jsonl"):
        docs=sorted((json.loads(l) for l in (a.root/name).read_text().splitlines()),
                    key=lambda d:(len(d["messages"]),d["corpus_id"]))
        # Fixed by document size, not relevance or any previous metric.
        selected.extend([docs[len(docs)//2],docs[-2],docs[-1]])
    a.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for j,doc in enumerate(selected):
        opts=dict(counter=counter,embedder=model,facts_ratio=0,annotate=False,
                  conflicts=ConflictConfig(enabled=False),guard_memories=True,strict_budget=True,
                  resolve_dates=False)
        archive=NoMem.deep_retrieval(max_tokens=4000,user_id="target",session_id="archive",**opts)
        try:
            reader=NoMem.deep_retrieval(max_tokens=4000,db=archive.store,user_id="target",
                           session_id="active",scope="user",**opts)
            foreign=NoMem.deep_retrieval(max_tokens=4000,db=archive.store,user_id="foreign",
                            session_id="archive",**opts)
            ids=set()
            for k,b in enumerate(doc["messages"]):ids.add(archive.add_user(b["text"],timestamp=1700000000+k).id)
            decoy=foreign.add_user(doc["messages"][0]["text"],timestamp=1700000000)
            for qi,q in enumerate(sorted(doc["queries"],key=lambda x:int(x["id"]))[:2]):
                expected=None; pair={}
                for arm in (("on","off") if (j+qi)%2 else ("off","on")):
                    reader.cache_rendered_lines=arm=="on"
                    start=time.perf_counter()
                    ctx=reader.build_context(q["text"],scope="user")
                    ms=(time.perf_counter()-start)*1000
                    pids={e.ref for e in ctx.log if e.action in ("retrieved","added") and isinstance(e.ref,int)}
                    assert pids<=ids and decoy.id not in pids
                    assert ctx.tokens_used<=4000
                    assert ctx.tokens_used==sum(counter.count_message(x["role"],x["content"]) for x in ctx.messages)
                    assert reader._render_memo is None
                    current=fp(ctx)
                    if expected is None:expected=current
                    else:assert expected==current
                    pair[arm]=dict(ms=ms,tokens=ctx.tokens_used)
                rows.append(dict(pair=len(rows),split=doc["split"],blocks=len(doc["messages"]),**pair))
                (a.out/"rows.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
                print(f"parity pass {len(rows)}",flush=True)
        finally:
            archive.close()
            if hasattr(model,"_mats"):model._mats.clear()
    s={"pairs":len(rows),"builds":2*len(rows),"filings":len(selected),"counter":counter.signature(),
       "parity":len(rows),"budget_violations":0,"scope_violations":0,"api_calls":0,"api_cost_usd":0}
    for arm in ("off","on"):
        ts=[r[arm]["ms"] for r in rows]
        s[arm]=dict(p50_ms=statistics.median(ts),p95_ms=pct95(ts),mean_ms=statistics.mean(ts))
    (a.out/"summary.json").write_text(json.dumps(s,indent=2)+"\n")
    print(json.dumps(s,indent=2))
if __name__=="__main__":main()
