"""Paired question/cluster analysis of the offline experiment, no LLM calls."""
import argparse
import json
import random
import statistics as stats
from collections import defaultdict
from pathlib import Path

def analyze(data, reps=10000):
    mode_rows = defaultdict(dict)
    for r in data["rows"]:
        key = (r["conv"], r["qi"])
        if key in mode_rows[r["mode"]]:
            raise ValueError(f"duplicate row: {r['mode']} {key}")
        mode_rows[r["mode"]][key] = r
    baseline = mode_rows["base"]
    paired = {}
    for mode, rows in mode_rows.items():
        if mode == "base":
            continue
        if rows.keys() != baseline.keys():
            raise ValueError("question sets differ")
        paired[mode] = {}
        for group in ("overall", "temporal", "gated"):
            keys = [k for k,r in baseline.items() if group=="overall" or
                    group=="temporal" and r["category"]=="temporal" or group=="gated" and r["gated"]]
            paired[mode][group] = {}
            for metric in ("recall","all","front","edge"):
                groups = defaultdict(list)
                diffs = [float(rows[k][metric])-float(baseline[k][metric]) for k in keys]
                for k,d in zip(keys,diffs):
                    groups[k[0]].append(d)
                clusters = [(sum(v),len(v)) for v in groups.values()]
                rng = random.Random(20261223)
                draws = []
                for _ in range(reps):
                    sample = rng.choices(clusters,k=len(clusters))
                    draws.append(100*sum(x[0] for x in sample)/sum(x[1] for x in sample))
                draws.sort()
                paired[mode][group][metric] = {
                    "delta_pp":round(100*stats.mean(diffs),4),
                    "ci95_pp":[round(draws[int(.025*(reps-1))],4),round(draws[int(.975*(reps-1))],4)],
                    "improved":sum(x>1e-9 for x in diffs),"worsened":sum(x< -1e-9 for x in diffs),
                    "unchanged":sum(abs(x)<=1e-9 for x in diffs),
                }
    return {k:v for k,v in data.items() if k!="rows"} | {
        "native_context_builds":sum(r["ms"] is not None for r in data["rows"]),
        "paired":paired,"bootstrap_replicates":reps,"seed":20261223,
        "note":"Exploratory conversation-cluster bootstrap; multiple comparisons, only ten clusters."}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(analyze(json.loads(args.input.read_text())),indent=2)+"\n")
