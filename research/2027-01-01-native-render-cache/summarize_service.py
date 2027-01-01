"""Check complete paired service response digests and aggregate isolated trials."""
import argparse
import json
from pathlib import Path
import statistics

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--counter",choices=("approx","script","exact"),nargs="+",default=("approx","script"))
    p.add_argument("--rounds",type=int,default=3)
    a=p.parse_args();out={};comparisons=builds=0
    for counter in a.counter:
        arms=("base","off","on") if counter in ("approx","exact") else ("off","on")
        runs={arm:[] for arm in arms};matched=0
        for j in range(a.rounds):
            r={arm:json.loads((a.root/f"{counter}-{arm}-{j}.json").read_text()) for arm in arms}
            for arm in arms:
                x=r[arm]
                assert x["requests"]==len(x["rows"]) and x["budget_violations"]==x["scope_violations"]==x["busy_errors"]==0
                runs[arm].append({k:v for k,v in x.items() if k!="rows"})
                builds+=len(x["rows"])
            baseline=[(x["id"],x["digest"],x["tokens"]) for x in r[arms[0]]["rows"]]
            for arm in arms[1:]:
                assert baseline==[(x["id"],x["digest"],x["tokens"]) for x in r[arm]["rows"]]
                matched+=len(baseline)
        comparisons+=matched
        metrics={arm:{k:statistics.median(x[k] for x in runs[arm]) for k in
                      ("p50_ms","p95_ms","throughput","peak_rss_kib")} for arm in arms}
        out[counter]={"metrics":metrics,"runs":runs,"exact_response_comparisons":matched,
                      "median_speedup_off_on":metrics["off"]["p50_ms"]/metrics["on"]["p50_ms"],
                      "throughput_ratio_off_on":metrics["on"]["throughput"]/metrics["off"]["throughput"]}
        if "base" in metrics:out[counter]["default_p95_ratio_vs_release"]=metrics["off"]["p95_ms"]/metrics["base"]["p95_ms"]
    out.update(measured_service_requests=builds,exact_response_comparisons=comparisons,
               rounds=a.rounds,scope_violations=0,budget_violations=0,api_cost_usd=0)
    a.out.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k not in a.counter},indent=2))
if __name__=="__main__":main()
