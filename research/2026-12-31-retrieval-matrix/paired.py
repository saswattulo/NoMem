"""Paired question-level deltas, clustered bootstrap and adaptive controls."""
import argparse,json,random,statistics
from collections import defaultdict
from pathlib import Path
def load(path):return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def paired(rows):
    groups=defaultdict(dict)
    for r in rows:
        if r["sample"]:groups[r["qid"]][r["mode"]]=r
    modes=sorted({m for row in groups.values() for m in row if m!="baseline"})
    out={}
    for mode in modes:
        out[mode]={}
        pairs=[(d["baseline"],d[mode]) for d in groups.values() if "baseline" in d and mode in d]
        for cat in ["all"]+sorted({b["category"] for b,_ in pairs}):
            rr=pairs if cat=="all" else [(b,v) for b,v in pairs if b["category"]==cat]
            if not rr:continue
            out[mode][cat]={}
            for field in ["r200_n","r20_n","pack_n"]:
                diffs=[(v[field]-b[field])/b["gold_n"] for b,v in rr]
                clusters=defaultdict(list)
                for (b,_),d in zip(rr,diffs):clusters[b["group"]].append(d)
                gs=[(sum(xs),len(xs)) for _,xs in sorted(clusters.items())]
                rng=random.Random(20261231); sims=[]
                for _ in range(3000):
                    draw=rng.choices(gs,k=len(gs))
                    sims.append(100*sum(s for s,n in draw)/sum(n for s,n in draw))
                sims.sort()
                out[mode][cat][field]=dict(n=len(rr),delta_pp=100*statistics.mean(diffs),
                    ci95=[sims[75],sims[2924]],wins=sum(d>0 for d in diffs),losses=sum(d<0 for d in diffs),
                    ties=sum(d==0 for d in diffs),full_gained=sum(b[field]<b["gold_n"] and v[field]==v["gold_n"] for b,v in rr),
                    full_lost=sum(b[field]==b["gold_n"] and v[field]<v["gold_n"] for b,v in rr))
    return out

def adaptive(rows):
    by=defaultdict(dict)
    for r in rows:
        if r["sample"]:by[r["qid"]][r["mode"]]=r
    triples=[(r["baseline"],r["fixed2k"],r["adaptive2_4k"]) for r in by.values() if all(m in r for m in ("baseline","fixed2k","adaptive2_4k"))]
    if not triples:return None
    n=len(triples);low=sum(a["budget"]==2000 for _,_,a in triples)
    baseline=statistics.mean(b["pack_n"]/b["gold_n"] for b,_,_ in triples)
    adaptive=statistics.mean(a["pack_n"]/a["gold_n"] for _,_,a in triples)
    counterfactual=[(l["pack_n"]-b["pack_n"])/b["gold_n"] for b,l,_ in triples]
    rng=random.Random(42);draws=[]
    for _ in range(5000):
        draws.append(100*(baseline+sum(rng.sample(counterfactual,low))/n))
    draws.sort()
    oracle=[l if l["pack_n"]>=b["pack_n"] else b for b,l,_ in triples]
    return dict(n=n,low_budget_count=low,baseline=100*baseline,adaptive=100*adaptive,random_expected=statistics.mean(draws),random95=[draws[125],draws[4874]],
        baseline_mean_tokens=statistics.mean(b["tokens"] for b,_,_ in triples),adaptive_mean_tokens=statistics.mean(a["tokens"] for _,_,a in triples),
        oracle_mean_tokens=statistics.mean(r["tokens"] for r in oracle),oracle_context=100*statistics.mean(r["pack_n"]/r["gold_n"] for r in oracle))

def main():
    p=argparse.ArgumentParser();p.add_argument("--rows",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    rows=load(a.rows);result=dict(paired=paired(rows),adaptive=adaptive(rows))
    Path(a.out).write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
