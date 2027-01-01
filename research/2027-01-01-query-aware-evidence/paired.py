"""Recompute exploratory paired aggregation gap summary from v2 private metric rows."""
import argparse,json,statistics,random
from collections import defaultdict
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[r for f in sorted(a.root.glob("group-*.json")) for r in json.loads(f.read_text())["rows"]]
    summary={}
    for ret in ("baseline","subject_union"):
        for split in ("all","evaluation"):
            rr=[r for r in rows if r["retrieval"]==ret and r["category"]=="multi-hop" and r["complete"]
                and r["route"]=="aggregation" and "gap" in r and (split=="all" or r["group"]>=3)]
            by=defaultdict(dict);groups=defaultdict(list)
            for r in rr:by[r["qid"]][r["arm"]]=r
            for v in by.values():groups[v["native"]["group"]].append((v["native"]["gap"],v["v2_safe"]["gap"]))
            x=[v for g in groups.values() for v in g]
            chunks=list(groups.values());rng=random.Random(20270101);boot=[]
            for _ in range(5000):
                sample=[v for g in rng.choices(chunks,k=len(chunks)) for v in g]
                boot.append(statistics.median(b for a,b in sample)-statistics.median(a for a,b in sample))
            boot.sort()
            summary[ret+":"+split]=dict(n=len(x),groups=len(groups),
                native_median=statistics.median(a for a,b in x),candidate_median=statistics.median(b for a,b in x),
                median_paired_difference=statistics.median(b-a for a,b in x),closer=sum(b<a for a,b in x),
                farther=sum(b>a for a,b in x),unchanged=sum(b==a for a,b in x),
                exploratory_cluster_ci_median_difference=[boot[125],boot[4874]])
    a.out.write_text(json.dumps(summary,indent=2)+"\n")
if __name__=="__main__":main()
