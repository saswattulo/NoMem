"""Export only changed QA context pairs; no API calls. Keep output private."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from experiment import ProvenanceNoMem, BUDGET, gate, ingest, CATEGORIES
from nomem import ApproxCounter, RetrievalConfig, Model2VecEmbedder


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--mode",choices=("source","working","combined"),default="source")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--local",action="store_true",help="smoke only; use official runtime for QA")
    p.add_argument("--convs",type=int)
    p.add_argument("--limit-per-conversation",type=int,help="smoke only")
    a=p.parse_args()
    if a.local:
        from local_potion import LocalPotion
        encoder=LocalPotion(Path(a.model))
    else:
        encoder=Model2VecEmbedder(a.model)
    data=json.loads(a.data.read_text())[:a.convs]
    counts={"answerable":0,"gated":0,"changed":0}
    # Refuse overwrite of a potentially expensive earlier export.
    with a.out.open("x") as out:
        for ci,sample in enumerate(data):
            mem=ProvenanceNoMem(max_tokens=BUDGET,counter=ApproxCounter(),
                 retrieval_top_k=200,retrieval=RetrievalConfig(pool=200),
                 archival_ratio="auto",archival_max_ratio=.9,packing_strategy="rank",
                 embedder=encoder,session_id=f"conv{ci}")
            ingest(mem,sample["conversation"])
            picked=0
            for qi,qa in enumerate(sample["qa"]):
                if qa.get("category") not in CATEGORIES or "answer" not in qa:
                    continue
                counts["answerable"]+=1
                q=qa["question"]
                if not gate(q): continue
                counts["gated"]+=1
                if a.limit_per_conversation is not None and picked>=a.limit_per_conversation:
                    continue
                picked+=1
                pair=[]
                for mode in ("base",a.mode):
                    mem.mode=mode
                    start=time.perf_counter()
                    c=mem.build_context(q)
                    assert sum(mem.counter.count_message(m["role"],m["content"]) for m in c.messages)==c.tokens_used<=BUDGET
                    pair.append(dict(system="nomem-"+mode,budget=BUDGET,conv=ci,qid=f"{ci}-{qi}",
                         category=CATEGORIES[qa["category"]],question=q,gold=str(qa["answer"]),
                         context=c.text,context_tokens=c.tokens_used,
                         retrieval_ms=round((time.perf_counter()-start)*1000,2)))
                if pair[0]["context"]!=pair[1]["context"]:
                    counts["changed"]+=1
                    out.writelines(json.dumps(r)+"\n" for r in pair)
            mem.close()
    print(json.dumps(counts))

if __name__=="__main__": main()
