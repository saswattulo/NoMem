"""4K native-context temporal anchor ablation; no generation or gold in policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics as stat
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
from nomem import ApproxCounter, Model2VecEmbedder, NoMem, RetrievalConfig
from nomem.temporal import asks_when, find
from locomo_bench import CATEGORIES, ingest

BUDGET = 4000
MODES = ("base", "select", "order", "combined")
# Exclude question syntax, auxiliaries and pronouns. Strip the speaker
# prefix from messages so a matching speaker name isn't enough.
STOP = set("""when what which who whom whose how date day month year time week weekend
did do does done is am are was were be been being have has had can could
would will should shall a an the to of for in on at by with about from
and or but it its he she they him her his their them you your i me my we us
our this that these those as ago long many much some any""".split())


def terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold())) - STOP


class TemporalNoMem(NoMem):
    mode = "base"

    def anchor(self, message):
        if message.id not in self.anchors:
            # Speaker prefix is a dataset convention, not an event term.
            body = message.content.split(": ", 1)[-1]
            overlap = self.query_terms & terms(body)
            explicit_time = bool(find(body, message.created_at))
            # Direct temporal anchor must share at least one topic token.
            self.anchors[message.id] = bool(overlap and explicit_time)
        return self.anchors[message.id]

    def _packing_order(self, hits, log):
        self.anchors = {}
        self.query_terms = terms(self._query or "")
        self.hit_scores = {h.message.id: h.score for h in hits}
        if self.mode in ("select", "combined") and asks_when(self._query):
            return [h.message for h in sorted(
                hits, key=lambda h: h.score * (1.35 if self.anchor(h.message) else 1),
                reverse=True)]
        return super()._packing_order(hits, log)

    def _archival(self, query, recent, budget, log, scope):
        # Selection uses native allocation, conflict handling and packer.
        # Ordering changes the final retrieved list only, after selection.
        items, ids, used, reserved = super()._archival(query, recent, budget, log, scope)
        if items and self.mode in ("order", "combined") and asks_when(query):
            anchors = [m for m in items[1:] if self.anchor(m)]
            anchors = sorted(anchors, key=lambda m: self.hit_scores[m.id], reverse=True)[:5]
            chosen = {m.id for m in anchors}
            items = items[:1] + anchors + [m for m in items[1:] if m.id not in chosen]
        return items, ids, used, reserved


def measure(ctx, evidence):
    n = len(evidence)
    positions = []
    for m in evidence:
        spans = []
        for text in {m.content, m.dated_content}:
            start = ctx.text.find(text)
            if start >= 0:
                spans.append((start + len(text) / 2) / max(1, len(ctx.text)))
        if spans:
            positions.append(min(spans))  # first occurrence midpoint
    return dict(recall=len(positions)/n, all=len(positions)==n,
                front=sum(p <= .25 for p in positions)/n,
                edge=sum(p <= .25 or p >= .75 for p in positions)/n,
                middle=sum(.25 < p < .75 for p in positions)/n)


def worker(args):
    ci, sample, model, local, archival = args
    if local:
        from local_potion import LocalPotion
        encoder = LocalPotion(Path(model))
    else:
        encoder = Model2VecEmbedder(model)
    mem = TemporalNoMem(max_tokens=BUDGET, counter=ApproxCounter(),
                         retrieval_top_k=200, retrieval=RetrievalConfig(pool=200),
                         archival_ratio=archival, archival_max_ratio=.9,
                         packing_strategy="rank", embedder=encoder, session_id=f"conv{ci}")
    by_dia, _ = ingest(mem, sample["conversation"])
    rows = []
    for qi, qa in enumerate(sample["qa"]):
        if qa.get("category") not in CATEGORIES:
            continue
        evidence = {by_dia[e].id: by_dia[e] for e in qa.get("evidence", []) if e in by_dia}
        if not evidence:
            continue
        query = qa["question"]
        gated = asks_when(query)
        contexts = {}
        modes = MODES[qi % 4:] + MODES[:qi % 4] if gated else ("base",)
        for mode in modes:
            mem.mode = mode
            t = time.perf_counter()
            ctx = mem.build_context(query)
            elapsed = (time.perf_counter() - t) * 1000
            actual = sum(mem.counter.count_message(m["role"], m["content"]) for m in ctx.messages)
            assert actual == ctx.tokens_used <= BUDGET, (ci, qi, mode, actual, ctx.tokens_used)
            retrieved = {e.ref for e in ctx.log if e.action == "retrieved"}
            working = {e.ref for e in ctx.log if e.action == "added" and e.tier == "working"}
            assert not retrieved & working
            result = measure(ctx, list(evidence.values()))
            contexts[mode] = (ctx.text, ctx.tokens_used, retrieved, working, result, elapsed)
        if gated:
            for one, two in (("base","order"),("select","combined")):
                a,b = contexts[one],contexts[two]
                assert a[1:4] == b[1:4], (ci,qi,one,two)
                assert a[4]["recall"] == b[4]["recall"], (ci,qi,"evidence changed")
        for mode in MODES:
            ctx, tok, rid, wid, metrics, elapsed = contexts.get(mode, contexts["base"])
            rows.append(dict(conv=ci, qi=qi, category=CATEGORIES[qa["category"]], gated=gated,
                             mode=mode, tokens=tok, ms=elapsed if mode in contexts else None,
                             changed=ctx != contexts["base"][0], **metrics))
    mem.close()
    return rows


def summary(rows):
    out = {}
    for mode in MODES:
        out[mode] = {}
        for group in ("overall", "gated", *CATEGORIES.values()):
            rs = [r for r in rows if r["mode"] == mode and
                  (group == "overall" or group == "gated" and r["gated"] or r["category"] == group)]
            if rs:
                ms = [r["ms"] for r in rs if r["ms"] is not None]
                out[mode][group] = dict(n=len(rs), gated=sum(r["gated"] for r in rs),
                    changed=sum(r["changed"] for r in rs),
                    **{k: round(100*stat.mean(r[k] for r in rs), 4) for k in ("recall","all","front","edge","middle")},
                    avg_tokens=round(stat.mean(r["tokens"] for r in rs),2),
                    measured_builds=len(ms), measured_p50_ms=round(stat.median(ms),2) if ms else None)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--local", action="store_true", help="exploratory local WordPiece fallback")
    p.add_argument("--archival", choices=["auto","0.3"], default="auto")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--convs", type=int)
    a = p.parse_args()
    data = json.loads(a.data.read_text())[:a.convs]
    rows = []
    archival = a.archival if a.archival=="auto" else float(a.archival)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for group in ex.map(worker, [(i,s,a.model,a.local,archival) for i,s in enumerate(data)]):
            rows.extend(group)
            print("completed", group[0]["conv"], flush=True)
    result = dict(budget=BUDGET, k=200, pool=200, archival=archival,
                  local=a.local, dataset_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
                  summary=summary(rows), rows=rows)
    a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result["summary"],indent=2))

if __name__ == "__main__":
    main()
