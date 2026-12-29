"""Date provenance ablation at fixed 4K, no LLM calls."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import statistics as stat
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from nomem import NoMem, ApproxCounter, Model2VecEmbedder, RetrievalConfig
from nomem.temporal import find, asks_when
from locomo_bench import ingest, CATEGORIES

BUDGET = 4000
MODES = ("base", "source", "working", "combined")
DURATION = re.compile(r"^\s*(?:how long\b|how many (?:days|weeks|months|years|hours)\b|how old\b)", re.I)
HEADER = ("Relevant earlier context (brackets: message date; ref: resolved time "
          "expression, not proof an event occurred):")


def gate(query):
    return asks_when(query) or bool(DURATION.search(query or ""))


@lru_cache(maxsize=32768)
def refs(text, timestamp):
    return tuple(find(text, timestamp))


@lru_cache(maxsize=32768)
def marked(text, timestamp):
    """Same parser and relative labels as native dated(); identify provenance."""
    out, pos = [], 0
    for ref in refs(text, timestamp):
        if ref.relative:
            out += [text[pos:ref.end], f" (ref: {ref.label})"]
            pos = ref.end
    return "".join(out) + text[pos:]


class ProvenanceNoMem(NoMem):
    mode = "base"
    active = False

    def build_context(self, query=None, **kwargs):
        self.active = gate(query)
        self.working_cache = {}
        try:
            return super().build_context(query, **kwargs)
        finally:
            self.active = False

    def _shown(self, m):
        base = super()._shown(m)
        if self.active and self.mode in ("source", "combined") and base != m.content:
            return marked(m.content, m.created_at)
        return base

    def _retrieved_block(self, items):
        block = super()._retrieved_block(items)
        if self.active and self.mode in ("source", "combined") and not self.guard_memories:
            old = "Relevant earlier context:"
            assert block["content"].startswith(old)
            block["content"] = HEADER + block["content"][len(old):]
        return block

    def _working_view(self, recent):
        if not self.active or self.mode not in ("working", "combined"):
            return recent
        # Render working turns before both exclusion probe and actual fill.
        # The original stored message is never mutated. Recount clones.
        result = []
        for m in recent:
            if m.id not in self.working_cache:
                stamp = datetime.fromtimestamp(m.created_at).strftime("%Y-%m-%d")
                body = f"[said {stamp}] " + marked(m.content, m.created_at)
                self.working_cache[m.id] = replace(m, content=body, tokens=None)
            result.append(self.working_cache[m.id])
        return result

    def _window_ids(self, recent, budget):
        return super()._window_ids(self._working_view(recent), budget)

    def _fill_working(self, recent, budget, skip_ids, log):
        return super()._fill_working(self._working_view(recent), budget, skip_ids, log)


def measure(ctx, gold, all_messages, mode, gated):
    arch = {e.ref for e in ctx.log if e.action == "retrieved"}
    work = {e.ref for e in ctx.log if e.action == "added" and e.tier == "working"}
    assert not arch & work
    direct = arch | work
    decorated_work = gated and mode in ("working", "combined")
    n, found, covered, stamped = len(gold), 0, 0, 0
    rel_gold = rel_found = relative_shown = rel_explicit = 0
    date_disagrees = multi_dates = 0
    working_gold = unstamped_working = 0
    for m in gold:
        time_refs = refs(m.content, m.created_at)
        relative = [r for r in time_refs if r.relative]
        if relative:
            rel_gold += 1
        if any(not r.t_start <= m.created_at <= r.t_end for r in time_refs):
            date_disagrees += 1
        if len({(r.t_start,r.t_end) for r in time_refs}) > 1:
            multi_dates += 1
        variants = {m.content, m.dated_content, marked(m.content, m.created_at)}
        shown = any(v in ctx.text for v in variants)
        found += shown
        covered += m.id in direct
        stamped += m.id in arch or (m.id in work and decorated_work)
        working_gold += m.id in work
        unstamped_working += m.id in work and not decorated_work
        if relative and m.id in direct:
            rel_found += 1
            relative_shown += int(m.dated_content in ctx.text or marked(m.content,m.created_at) in ctx.text)
            rel_explicit += int(marked(m.content,m.created_at) in ctx.text)
    return dict(recall=found/n, all=found==n, id_recall=covered/n, source_recall=stamped/n,
                gold_n=n, relative_gold=rel_gold, relative_selected=rel_found,
                relative_shown=relative_shown, relative_explicit=rel_explicit,
                source_differs=date_disagrees, multiple_ranges=multi_dates,
                working_gold=working_gold, unstamped_working=unstamped_working,
                archived=len(arch), working=len(work),
                ref_ranges=len({(r.t_start,r.t_end) for i in direct
                                for r in refs(all_messages[i].content,all_messages[i].created_at)}))


def worker(args):
    ci, sample, model, local = args
    if local:
        from local_potion import LocalPotion
        enc=LocalPotion(Path(model))
    else:
        enc=Model2VecEmbedder(model)
    mem=ProvenanceNoMem(max_tokens=BUDGET,counter=ApproxCounter(),retrieval_top_k=200,
        retrieval=RetrievalConfig(pool=200),archival_ratio="auto",archival_max_ratio=.9,
        packing_strategy="rank",embedder=enc,session_id=f"conv{ci}")
    by_dia,_=ingest(mem,sample["conversation"])
    all_messages={m.id:m for m in by_dia.values()}
    rows=[]
    for qi,qa in enumerate(sample["qa"]):
        if qa.get("category") not in CATEGORIES:
            continue
        gold={by_dia[e].id:by_dia[e] for e in qa.get("evidence",[]) if e in by_dia}
        if not gold:
            continue
        query=qa["question"]
        gated=gate(query)
        results={}
        modes=MODES[qi%4:]+MODES[:qi%4] if gated else ("base",)
        for mode in modes:
            mem.mode=mode
            t=time.perf_counter()
            ctx=mem.build_context(query)
            elapsed=(time.perf_counter()-t)*1000
            assert sum(mem.counter.count_message(m["role"],m["content"]) for m in ctx.messages)==ctx.tokens_used<=BUDGET
            results[mode]=(ctx.text,ctx.tokens_used,measure(ctx,list(gold.values()),all_messages,mode,gated),elapsed)
        for mode in MODES:
            ctx,tok,metrics,elapsed=results.get(mode,results["base"])
            rows.append(dict(conv=ci,qi=qi,category=CATEGORIES[qa["category"]],gated=gated,
                             mode=mode,tokens=tok,ms=elapsed if mode in results else None,
                             changed=ctx!=results["base"][0],**metrics))
    mem.close()
    return rows


def summary(rows):
    out={}
    for mode in MODES:
        out[mode]={}
        for group in ("overall","gated",*CATEGORIES.values()):
            rs=[r for r in rows if r["mode"]==mode and (group=="overall" or
                 group=="gated" and r["gated"] or r["category"]==group)]
            if not rs: continue
            ms=[r["ms"] for r in rs if r["ms"] is not None]
            totals={k:sum(r[k] for r in rs) for k in ("gold_n","relative_gold","relative_selected","relative_shown",
                        "relative_explicit","source_differs","multiple_ranges","working_gold","unstamped_working")}
            out[mode][group]=dict(n=len(rs),gated=sum(r["gated"] for r in rs),changed=sum(r["changed"] for r in rs),
                **{k:round(100*stat.mean(r[k] for r in rs),4) for k in ("recall","all","id_recall","source_recall")},
                **totals,avg_refs=round(stat.mean(r["ref_ranges"] for r in rs),2),
                avg_tokens=round(stat.mean(r["tokens"] for r in rs),2),measured_builds=len(ms),
                p50_ms=round(stat.median(ms),2) if ms else None)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--local",action="store_true")
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--convs",type=int)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    data=json.loads(a.data.read_text())[:a.convs]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for group in ex.map(worker,[(i,s,a.model,a.local) for i,s in enumerate(data)]):
            rows.extend(group)
            print("completed",group[0]["conv"],flush=True)
    result=dict(budget=BUDGET,k=200,pool=200,archival="auto",local=a.local,
                dataset_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
                summary=summary(rows),rows=rows)
    a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result["summary"],indent=2))

if __name__=="__main__": main()
