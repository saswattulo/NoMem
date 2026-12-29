"""Paired cluster-bootstrap summary, with no raw messages in output."""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

def analyze(data, reps=10000):
    arms=defaultdict(dict)
    for row in data["rows"]:
        key=row["conv"],row["qi"]
        assert key not in arms[row["mode"]]
        arms[row["mode"]][key]=row
    base=arms["base"]
    paired={}
    for arm, rows in arms.items():
        if arm=="base": continue
        assert rows.keys()==base.keys()
        paired[arm]={}
        for group in ("overall","temporal","gated"):
            keys=[k for k,r in base.items() if group=="overall" or
                  group=="temporal" and r["category"]=="temporal" or group=="gated" and r["gated"]]
            paired[arm][group]={}
            for metric in ("recall","all","id_recall","source_recall"):
                diffs=[float(rows[k][metric])-float(base[k][metric]) for k in keys]
                clusters=defaultdict(list)
                for k,d in zip(keys,diffs): clusters[k[0]].append(d)
                sums=[(sum(v),len(v)) for v in clusters.values()]
                rng=random.Random(20261223)
                samples=[]
                for _ in range(reps):
                    sample=rng.choices(sums,k=len(sums))
                    samples.append(100*sum(x[0] for x in sample)/sum(x[1] for x in sample))
                samples.sort()
                paired[arm][group][metric]=dict(delta_pp=round(100*statistics.mean(diffs),4),
                    ci95_pp=[round(samples[int((reps-1)*.025)],4),round(samples[int((reps-1)*.975)],4)],
                    improved=sum(d>1e-9 for d in diffs),worsened=sum(d < -1e-9 for d in diffs),
                    unchanged=sum(abs(d)<=1e-9 for d in diffs))
    return {k:v for k,v in data.items() if k!="rows"} | {
        "native_context_builds":sum(r["ms"] is not None for r in data["rows"]),
        "paired":paired,"bootstrap_replicates":reps,"seed":20261223,
        "note":"Exploratory paired cluster bootstrap across 10 conversations, no multiple-comparison adjustment."}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(analyze(json.loads(a.input.read_text())),indent=2)+"\n")
