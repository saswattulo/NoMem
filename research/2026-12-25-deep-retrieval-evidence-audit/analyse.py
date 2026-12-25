"""Free (no-LLM) evidence-recall + packing audit of NoMem.deep_retrieval()
(4K budget, retrieval_top_k=200, pool=200, archival_ratio="auto").

For every LoCoMo question, checks whether each gold evidence turn is:
  A) not among the top-200 search candidates at all (retrieval miss)
  B) among the top-200 candidates but not packed into the built context
     (packing miss)
  C) among the top-200 candidates and packed into the built context (present)

Uses the audit-corrected gold evidence (dial481/locomo-audit errors.json)
where available, same as research/2026-12-05-locomo-failure-analysis.

No paid LLM calls. Writes one JSON line per evidence turn to OUT as it
goes (resumable: a conversation already fully written is skipped).
"""
import json
import os
import sys

sys.path.insert(0, "/tmp/nomem_check/benchmarks")
from qa_bench import _turns, _questions, CATEGORIES, ApproxCounter  # noqa: E402
from locomo_text import turn_caption  # noqa: E402

from nomem import NoMem  # noqa: E402
from nomem.embed import Model2VecEmbedder  # noqa: E402
from nomem.retrieval import RetrievalConfig  # noqa: E402

DATA = "/tmp/nomem_check/benchmarks/data/locomo10.json"
AUDIT = "/tmp/audit/errors.json"
OUT = "/tmp/analysis/deep_retrieval_evidence_audit.jsonl"

data = json.load(open(DATA))
audit = {e["question_id"]: e for e in json.load(open(AUDIT))}

done_convs = set()
if os.path.exists(OUT):
    for line in open(OUT):
        done_convs.add(json.loads(line)["conv"])

emb = Model2VecEmbedder()

for ci, sample in enumerate(data):
    if ci in done_convs:
        print(f"conv {ci} already done, skipping", file=sys.stderr)
        continue
    conv = sample["conversation"]
    mem = NoMem(
        max_tokens=4000,
        counter=ApproxCounter(),  # matches qa_bench.py's own convention
        session_id=f"conv{ci}",
        retrieval_top_k=200,
        retrieval=RetrievalConfig(pool=200),
        archival_ratio="auto",
        embedder=emb,
    )
    by_dia = {}
    for _, base, i, turn in _turns(conv):
        m = mem.add("user", f"{turn['speaker']}: {turn['text']}", timestamp=base + i * 30,
                    caption=turn_caption(turn))
        by_dia[turn["dia_id"]] = (m.id, turn)

    rows = []
    for qi, qa in _questions(sample):
        qid = f"{ci}-{qi}"
        hits = mem.search_hits(qa["question"], 200)
        retrieved_ids = {h.message.id for h in hits}

        res = mem.build_context(query=qa["question"])
        ctx_text = res.text

        a = audit.get(f"locomo_{ci}_qa{qi}")
        ev = qa.get("evidence", [])
        if a and a.get("correct_evidence"):
            ev = a["correct_evidence"]
        if a and a.get("error_type") == "WRONG_GOLD":
            continue  # bad gold answer itself, not a retrieval question

        for d in ev:
            d = d.strip()
            if d not in by_dia:
                continue
            mid, turn = by_dia[d]
            retrieved = mid in retrieved_ids
            packed = turn["text"] in ctx_text or (turn.get("blip_caption") or "") in ctx_text
            bucket = "C_packed" if (retrieved and packed) else (
                "B_retrieved_not_packed" if retrieved else "A_not_retrieved")
            rows.append({
                "conv": ci, "qid": qid, "category": CATEGORIES[qa["category"]],
                "dia": d, "bucket": bucket,
            })
    mem.close()
    with open(OUT, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"conv {ci} done, {len(rows)} evidence rows written", file=sys.stderr)

print("all conversations done")
