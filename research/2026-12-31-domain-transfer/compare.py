"""Paired document/group-cluster bootstrap, never question-level resampling."""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pair(a, b):
    key = lambda r: (r["domain"], r["split"], r["corpus_id"], r["qid"])
    aa, bb = {key(r): r for r in a}, {key(r): r for r in b}
    if len(aa) != len(a) or len(bb) != len(b) or aa.keys() != bb.keys():
        raise ValueError("unpaired or duplicate questions")
    if any((aa[k]["gold_n"], aa[k]["group"], aa[k]["label"]) !=
           (bb[k]["gold_n"], bb[k]["group"], bb[k]["label"]) for k in aa):
        raise ValueError("incompatible evidence/group metadata")
    return [(aa[k], bb[k]) for k in sorted(aa)]


def cluster_ci(pairs, key, draws=5000, seed=20261231):
    groups = defaultdict(list)
    for a, b in pairs:
        if a[key] is not None and b[key] is not None:
            groups[a["group"]].append(b[key]-a[key])
    chunks = [groups[g] for g in sorted(groups)]
    if not chunks:
        return None
    rng = random.Random(seed)
    observed = statistics.mean(x for c in chunks for x in c)
    if len(chunks) < 2:
        return {"delta": observed, "ci95": None, "clusters": len(chunks)}
    # Weight questions equally, resample entire groups to preserve dependence.
    sims = []
    for _ in range(draws):
        sampled = rng.choices(chunks, k=len(chunks))
        sims.append(sum(map(sum, sampled))/sum(map(len, sampled)))
    sims.sort()
    return {"delta": observed, "ci95": [sims[int(.025*draws)], sims[int(.975*draws)-1]],
            "clusters": len(chunks)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True, help="completed run directory")
    p.add_argument("--candidate", type=Path, required=True, help="completed run directory")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sa, sb = [json.loads((d/"summary.json").read_text()) for d in [a.baseline,a.candidate]]
    for key in ("input_sha256","split","counter","budget","seed","scope"):
        if sa[key] != sb[key]:
            p.error(f"incomparable runs: {key}")
    rows_a, rows_b = [read(d/"rows.jsonl") for d in [a.baseline,a.candidate]]
    if len(rows_a) != sa["overall"]["queries"] or len(rows_b) != sb["overall"]["queries"]:
        p.error("row count mismatch with completed summary")
    pairs = pair(rows_a, rows_b)
    result = {}
    for domain in sorted({x["domain"] for x,y in pairs}):
        part = [(x,y) for x,y in pairs if x["domain"] == domain]
        result[domain] = {key: cluster_ci(part,key) for key in
                          ("r5","r200","context_recall","all_evidence","tokens")}
        result[domain]["n"] = len(part)
        result[domain]["failure_buckets"] = {
            name: {kind: sum(x["gold_n"] and test(x) for x in selected)
                   for kind,test in {
                       "complete": lambda r:r["all_evidence"],
                       "candidate_gap": lambda r:not r["all_evidence"] and r["r200"]<1,
                       "packing_gap": lambda r:not r["all_evidence"] and r["r200"]==1,
                   }.items()}
            for name,selected in [("baseline",[x for x,y in part]),("candidate",[y for x,y in part])]}
    with a.out.open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
