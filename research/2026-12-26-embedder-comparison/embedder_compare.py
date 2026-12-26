"""Free (no-LLM) comparison of Model2Vec potion-base-8M vs.
SentenceTransformerEmbedder (bge-small-en-v1.5) for NoMem.deep_retrieval(),
across all 1,533 answerable LoCoMo questions.

Prepared per the coordinator's 2026-12-25 request, alongside the proposed
deep_retrieval() paid scoring run. NOT YET RUN pending Saswat's go-ahead
(his standing rule covers free benchmark runs too, not just paid ones).

Measures, for each embedder:
  - same evidence-recall + packing audit as
    research/2026-12-25-deep-retrieval-evidence-audit/analyse.py, on EVERY
    answerable question (not just current misses) so a regression on an
    already-working question is visible, not just gains on misses.
  - add() and search() latency (p50/p95, ms) and peak RSS, since a
    heavier embedder costs NoMem some of its small-and-fast appeal.
"""
import json
import os
import resource
import sys
import time

sys.path.insert(0, "/tmp/nomem_check/benchmarks")
from qa_bench import _turns, _questions, CATEGORIES, ApproxCounter  # noqa: E402
from locomo_text import turn_caption  # noqa: E402
from nomem import NoMem  # noqa: E402
from nomem.retrieval import RetrievalConfig  # noqa: E402

DATA = "/tmp/nomem_check/benchmarks/data/locomo10.json"
AUDIT = "/tmp/audit/errors.json"
OUT_DIR = "/tmp/analysis/embedder_compare"
os.makedirs(OUT_DIR, exist_ok=True)


def _rss_mb(key="VmRSS:"):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def _peak_mb():
    hwm = _rss_mb("VmHWM:")
    if hwm == hwm:
        return hwm
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = min(len(xs) - 1, int(len(xs) * p))
    return xs[i]


def make_embedder(name):
    if name == "model2vec":
        from nomem.embed import Model2VecEmbedder
        return Model2VecEmbedder()
    if name == "bge-small":
        from nomem.embed import SentenceTransformerEmbedder
        return SentenceTransformerEmbedder()  # default: BAAI/bge-small-en-v1.5
    raise ValueError(name)


def run(embedder_name, out_path):
    data = json.load(open(DATA))
    audit = {e["question_id"]: e for e in json.load(open(AUDIT))}
    emb = make_embedder(embedder_name)

    add_ms, search_ms = [], []
    rss0 = _rss_mb()
    rows = []

    for ci, sample in enumerate(data):
        conv = sample["conversation"]
        mem = NoMem(max_tokens=4000, counter=ApproxCounter(), session_id=f"conv{ci}",
                    retrieval_top_k=200, retrieval=RetrievalConfig(pool=200),
                    archival_ratio="auto", embedder=emb)
        by_dia = {}
        for _, base, i, turn in _turns(conv):
            t0 = time.perf_counter()
            m = mem.add("user", f"{turn['speaker']}: {turn['text']}", timestamp=base + i * 30,
                        caption=turn_caption(turn))
            add_ms.append(1000 * (time.perf_counter() - t0))
            by_dia[turn["dia_id"]] = (m.id, turn)

        for qi, qa in _questions(sample):
            qid = f"{ci}-{qi}"
            t0 = time.perf_counter()
            hits = mem.search_hits(qa["question"], 200)
            search_ms.append(1000 * (time.perf_counter() - t0))
            retrieved_ids = {h.message.id for h in hits}
            res = mem.build_context(query=qa["question"])
            ctx_text = res.text
            a = audit.get(f"locomo_{ci}_qa{qi}")
            ev = qa.get("evidence", [])
            if a and a.get("correct_evidence"):
                ev = a["correct_evidence"]
            if a and a.get("error_type") == "WRONG_GOLD":
                continue
            for d in ev:
                d = d.strip()
                if d not in by_dia:
                    continue
                mid, turn = by_dia[d]
                retrieved = mid in retrieved_ids
                packed = turn["text"] in ctx_text or (turn.get("blip_caption") or "") in ctx_text
                bucket = "C_packed" if (retrieved and packed) else (
                    "B_retrieved_not_packed" if retrieved else "A_not_retrieved")
                rows.append({"conv": ci, "qid": qid, "category": CATEGORIES[qa["category"]],
                            "dia": d, "bucket": bucket})
        mem.close()
        print(f"[{embedder_name}] conv {ci} done, {len(rows)} evidence rows so far", file=sys.stderr)

    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    perf = {
        "embedder": embedder_name,
        "add_ms_p50": round(_pct(add_ms, 0.5), 2),
        "add_ms_p95": round(_pct(add_ms, 0.95), 2),
        "search_ms_p50": round(_pct(search_ms, 0.5), 2),
        "search_ms_p95": round(_pct(search_ms, 0.95), 2),
        "rss_start_mb": round(rss0, 1),
        "rss_end_mb": round(_rss_mb(), 1),
        "peak_rss_mb": round(_peak_mb(), 1),
    }
    with open(out_path.replace(".jsonl", ".perf.json"), "w") as f:
        json.dump(perf, f, indent=2)
    print(json.dumps(perf, indent=2))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "model2vec"
    run(which, f"{OUT_DIR}/{which}.jsonl")
