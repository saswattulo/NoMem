"""Aggregate question-level JSONL from budget_sweep.py to summary CSV."""
import csv, json, statistics, sys
from collections import defaultdict
from pathlib import Path
def summarize(path):
    groups=defaultdict(list)
    for l in Path(path).read_text().splitlines():
        r=json.loads(l)
        groups[(r["method"],r["budget"],"overall")].append(r)
        groups[(r["method"],r["budget"],r["category"])].append(r)
    for (method,budget,category),rs in sorted(groups.items()):
        def avg(key):
            vals=[r[key] for r in rs if r[key] is not None]
            return statistics.mean(vals) if vals else None
        def pct(key):
            return round(100 * avg(key),4)
        ms=sorted(r["latency_ms"] for r in rs)
        yield {"experiment":Path(path).stem,"method":method,"budget":budget,"category":category,
               "questions":len(rs),"mean_evidence_recall_pct":pct("recall"),
               "any_evidence_pct":pct("any"),"all_evidence_pct":pct("all"),
               "direct_id_recall_pct":round(100*statistics.mean(r["direct_id_found"]/r["gold"] for r in rs),4),
               "search_r5_pct":pct("r5"),"search_r100_pct":pct("r100"),
               "mean_context_tokens":round(avg("tokens"),3),
               "mean_archival_tokens":avg("retrieved_tokens"),
               "mean_recent_tokens":avg("recent_tokens"),"mean_fact_tokens":avg("facts_tokens"),
               "p50_ms":round(statistics.median(ms),3),"p95_ms":round(ms[min(len(ms)-1,int(.95*len(ms)))],3),
               "reported_budget_overruns":sum(r["overflow"] for r in rs)}
if __name__=="__main__":
    data=[r for p in sys.argv[2:] for r in summarize(p)]
    with open(sys.argv[1],"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
