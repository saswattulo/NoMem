"""Research-only query-residual reranking. Use official Model2Vec if available.

The fallback local WordPiece implementation is explicitly exploratory and
not asserted byte-identical to Model2Vec's tokenizer.
"""
from __future__ import annotations
import argparse
import json
import struct
import sys
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from experiment import ROOT, multi_intent, summarize
from nomem import NoMem, ApproxCounter, Model2VecEmbedder
from nomem.embed import Embedder
from nomem.textnorm import clean
from locomo_bench import ingest, CATEGORIES

class LocalPotion(Embedder):
    def __init__(self, path):
        cfg = json.loads((path / "tokenizer.json").read_text())["model"]
        assert cfg["type"] == "WordPiece"
        self.vocab = cfg["vocab"]
        self.unk = self.vocab[cfg["unk_token"]]
        with (path / "model.safetensors").open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(n))["embeddings"]
            assert meta["dtype"] == "F32"
            start, end = meta["data_offsets"]
            f.seek(8+n+start)
            self.mat = np.frombuffer(f.read(end-start), dtype="<f4").reshape(meta["shape"])
    @lru_cache(maxsize=65536)
    def piece(self, word):
        if len(word)>100:
            return ()
        ids = []
        i = 0
        while i<len(word):
            for j in range(len(word), i, -1):
                tok = ("" if i==0 else "##")+word[i:j]
                if tok in self.vocab:
                    ids.append(self.vocab[tok])
                    i=j
                    break
            else:
                return ()
        return tuple(ids)
    def encode(self, texts):
        result = []
        for text in texts:
            text = unicodedata.normalize("NFD",clean(text).lower())
            parts = []
            current = []
            for ch in text:
                cat = unicodedata.category(ch)
                if cat=="Mn" or cat in ("Cc","Cf") and not ch.isspace():
                    continue
                if ch.isspace() or cat.startswith("P") or ord(ch)<128 and not ch.isalnum():
                    if current:
                        parts.append("".join(current)); current=[]
                    if not ch.isspace():
                        parts.append(ch)
                else:
                    current.append(ch)
            if current: parts.append("".join(current))
            ids = [i for w in parts for i in self.piece(w) if i != self.unk]
            vec = self.mat[ids].mean(axis=0) if ids else np.zeros(self.mat.shape[1],dtype=np.float32)
            norm = np.linalg.norm(vec)
            result.append((vec/norm if norm else vec).tolist())
        return result

def residual_order(query, hits, k, enc, cache):
    if len(hits)<2: return hits
    ids = [h.message.id for h in hits]
    missing = [h for h in hits if h.message.id not in cache]
    if missing:
        for h,v in zip(missing,enc.encode([h.message.content for h in missing])):
            cache[h.message.id]=v
    M = np.asarray([cache[i] for i in ids],dtype=np.float32)
    M /= np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-8)
    q = np.asarray(enc.encode([query])[0],dtype=np.float32)
    norm=np.linalg.norm(q)
    if norm<1e-8: return hits[:k]
    q=q/norm
    relevance=np.asarray([max(0,h.score) for h in hits])
    if not relevance.max(): return hits[:k]
    relevance/=relevance.max()
    # Preserve the best fused hit and steer toward remaining query direction.
    # Soft projection, not orthogonal elimination: a repeated fact can matter.
    remaining=np.ones(len(hits),dtype=bool)
    order=[]
    residual=q.copy()
    for step in range(min(k,len(hits))):
        cosine=np.maximum(0,M @ residual)
        scores=relevance*(0.7 + 0.3*cosine)
        scores[~remaining]=-np.inf
        idx=0 if step==0 else int(np.argmax(scores))
        order.append(hits[idx]);remaining[idx]=False
        proj=max(0,float(residual @ M[idx]))
        residual -= 0.5*proj*M[idx]
    return order

def worker(args):
    ci,sample,budgets,model,local=args
    enc=LocalPotion(model) if local else Model2VecEmbedder(str(model))
    mem=NoMem(max_tokens=1000,counter=ApproxCounter(),retrieval_top_k="auto",
              session_id=f"conv{ci}",embedder=enc)
    by_dia,_=ingest(mem,sample["conversation"])
    original=mem.retriever.search
    cache={}
    rows=[]
    for qi,qa in enumerate(sample["qa"]):
        cat=qa.get("category")
        if cat not in CATEGORIES:continue
        ev={by_dia[e].id:by_dia[e] for e in qa.get("evidence",[]) if e in by_dia}
        if not ev:continue
        query=qa["question"]; gated=multi_intent(query)
        for budget in budgets:
            mem.max_tokens=budget
            for mode in ("base","residual"):
                found=[]
                def search(q,k,now,session):
                    hits=original(q,k,now,session)
                    if mode=="residual" and gated:
                        hits=residual_order(q,hits,k,enc,cache)
                    found.extend(h.message.id for h in hits)
                    return hits
                mem.retriever.search=search
                t0=time.perf_counter();ctx=mem.build_context(query);dt=time.perf_counter()-t0
                assert ctx.tokens_used<=budget
                n=sum(m.content in ctx.text or m.dated_content in ctx.text for m in ev.values())
                rows.append(dict(conv=ci,qi=qi,cat=CATEGORIES[cat],gated=gated,budget=budget,mode=mode,
                    recall=n/len(ev),all=n==len(ev),candidate=len(set(found)&ev.keys())/len(ev),
                    tokens=ctx.tokens_used,ms=dt*1000))
    mem.close();return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--local",action="store_true")
    ap.add_argument("--workers",type=int,default=5)
    ap.add_argument("--budget",nargs="+",type=int,default=[1000,4000])
    args=ap.parse_args()
    data=json.loads(args.data.read_text());rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for group in ex.map(worker,[(i,s,args.budget,args.model,args.local) for i,s in enumerate(data)]):
            rows.extend(group);print("finished conversation",group[0]["conv"],flush=True)
    # summarize() enumerates specific modes from the first experiment, so
    # here derive the same metrics directly for each arm.
    import statistics
    summary={}
    for budget in args.budget:
        summary[str(budget)]={}
        for mode in ("base","residual"):
            sel=[r for r in rows if r["budget"]==budget and r["mode"]==mode]
            summary[str(budget)][mode]={}
            for g in ["all","gated",*CATEGORIES.values()]:
                sub=[r for r in sel if g=="all" or g=="gated" and r["gated"] or r["cat"]==g]
                summary[str(budget)][mode][g]=dict(n=len(sub),recall=100*statistics.mean(r["recall"] for r in sub),
                    all=100*statistics.mean(r["all"] for r in sub),candidate=100*statistics.mean(r["candidate"] for r in sub),
                    p50_ms=statistics.median(r["ms"] for r in sub))
    args.out.write_text(json.dumps(dict(local=args.local,summary=summary,rows=rows),indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
