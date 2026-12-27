"""Paired descriptive and cluster-bootstrap comparisons from experiment JSONs."""
from __future__ import annotations
import argparse, json, random, statistics
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path(__file__).parent)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out={}
    for f in sorted(args.results.glob("*results.json")):
        data=json.loads(f.read_text())
        rows=data["rows"]; report={}
        for budget in sorted({r["budget"] for r in rows}):
            base={(r["conv"],r["qi"]):r for r in rows if r["budget"]==budget and r["mode"]=="base"}
            variants={}
            for mode in sorted({r["mode"] for r in rows}-{"base"}):
                alt={(r["conv"],r["qi"]):r for r in rows if r["budget"]==budget and r["mode"]==mode}
                assert base.keys()==alt.keys()
                metrics={}
                for cat in ("all","multi-hop","single-hop","temporal","open-domain","gated"):
                    keys=[k for k,r in base.items() if cat=="all" or cat=="gated" and r["gated"] or r["cat"]==cat]
                    diffs=[alt[k]["recall"]-base[k]["recall"] for k in keys]
                    cluster={i:[d for k,d in zip(keys,diffs) if k[0]==i] for i in sorted({k[0] for k in keys})}
                    rng=random.Random(20261221)
                    sums=[(sum(v),len(v)) for v in cluster.values()]
                    bootstrap=[]
                    for _ in range(5000):
                        draw=rng.choices(sums,k=len(sums))
                        bootstrap.append(100*sum(x[0] for x in draw)/sum(x[1] for x in draw))
                    bootstrap.sort()
                    metrics[cat]=dict(n=len(keys),
                        baseline=round(100*statistics.mean(base[k]["recall"] for k in keys),4),
                        variant=round(100*statistics.mean(alt[k]["recall"] for k in keys),4),
                        delta=round(100*statistics.mean(diffs),4),
                        ci95=[round(bootstrap[125],4),round(bootstrap[4874],4)],
                        improved=sum(d>0 for d in diffs),worsened=sum(d<0 for d in diffs),
                        base_all=round(100*statistics.mean(base[k]["all"] for k in keys),4),
                        all=round(100*statistics.mean(alt[k]["all"] for k in keys),4),
                        base_candidate=round(100*statistics.mean(base[k]["candidate"] for k in keys),4),
                        candidate=round(100*statistics.mean(alt[k]["candidate"] for k in keys),4),
                        base_ms=round(statistics.median(base[k]["ms"] for k in keys),4),
                        ms=round(statistics.median(alt[k]["ms"] for k in keys),4))
                variants[mode]=metrics
            report[str(budget)]=variants
        out[f.name]={"n_builds":len(rows),"metrics":report}
    args.out.write_text(json.dumps(out,indent=2))
if __name__=="__main__":main()
