"""Paired deltas and clustered bootstrap (LoCoMo conversations, LME items)."""
import argparse, gzip, json, random, statistics
from collections import defaultdict
from pathlib import Path
from run import summarize

METRICS={"r5":"r5_n","r20":"r20_n","r200":"retrieved_n","context":"packed_n"}
def paired(rows,seed=20261231,B=5000):
    by=defaultdict(dict)
    for row in rows:
        by[row["qid"]][row["mode"]]=row
    modes=sorted({r["mode"] for r in rows if r["mode"]!="baseline"})
    output={}
    for mode in modes:
        output[mode]={}
        for cat in ["all"]+sorted({r["category"] for r in rows}):
            pairs=[(a["baseline"],a[mode]) for a in by.values()
                if "baseline" in a and mode in a and (cat=="all" or a["baseline"]["category"]==cat)]
            output[mode][cat]={}
            for label,field in METRICS.items():
                points=[]; clusters=defaultdict(list); wins=losses=ties=0; gained=lost=0
                for b,v in pairs:
                    if field not in b or field not in v: continue
                    delta=(v[field]-b[field])/b["gold_n"]
                    points.append(delta);clusters[b["group"]].append(delta)
                    wins+=delta>0;losses+=delta<0;ties+=delta==0
                    gained+=b[field]<b["gold_n"] and v[field]==b["gold_n"]
                    lost+=b[field]==b["gold_n"] and v[field]<b["gold_n"]
                if not points: continue
                # Cluster weighting by sampled question count; preserve pairs.
                groups=[(sum(xs),len(xs)) for xs in clusters.values()]
                ci=None
                if len(groups)>=2:
                    rng=random.Random(seed)
                    sims=[]
                    for _ in range(B):
                        draw=rng.choices(groups,k=len(groups))
                        sims.append(100*sum(a for a,n in draw)/sum(n for a,n in draw))
                    sims.sort();ci=[sims[int(B*.025)],sims[int(B*.975)]]
                output[mode][cat][label]=dict(n=len(points),groups=len(groups),
                    delta_pp=100*statistics.mean(points),cluster_bootstrap_95=ci,
                    wins=int(wins),losses=int(losses),ties=int(ties),
                    fully_covered_gained=int(gained),fully_covered_lost=int(lost))
    return output

def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder");p.add_argument("--out",required=True);a=p.parse_args()
    folder=Path(a.folder)
    rows=[]
    if folder.is_file():
        opener=gzip.open if folder.suffix==".gz" else open
        with opener(folder,"rt") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    else:
        for f in sorted(folder.glob("group_*.json")):
            rows.extend(json.loads(f.read_text())["rows"])
    if not rows: raise SystemExit("No finished groups yet")
    counts=defaultdict(set)
    for r in rows:counts[r["mode"]].add(r["qid"])
    assert len({frozenset(x) for x in counts.values()})==1
    assert len(rows)==sum(map(len,counts.values()))
    out=dict(n_rows=len(rows),metrics=summarize(rows),paired=paired(rows))
    Path(a.out).write_text(json.dumps(out,indent=2)+"\n")
    for mode,stats in out["metrics"].items():
        print(mode,"all", {k:round(v,3) for k,v in stats["all"].items()})
        for cat,ss in stats.items():
            if cat in ("multi-hop","multi-session","open-domain"):
                print(" ",cat,{k:round(v,3) for k,v in ss.items()})
    print("paired deltas")
    for mode,cats in out["paired"].items():
        print(mode, {cat: vals for cat,vals in cats.items() if cat in ("all","multi-hop","multi-session","open-domain")})
if __name__=="__main__":main()
