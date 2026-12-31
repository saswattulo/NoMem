"""Paired summaries from the completed profile matrix; no new context builds."""
import argparse, gzip, json, statistics
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--out",required=True);a=p.parse_args()
 path=Path(a.input)
 with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as f:d=json.load(f)
 rows=d["rows"];result={"parity":d["parity"],"context_builds":len(rows),"budget_overruns":sum(not r["budget_ok"] for r in rows),"foreign":sum(r["foreign"] for r in rows),"by_kind":{}}
 for kind in ("domain","language"):
  rr=[r for r in rows if r["kind"]==kind]
  ix={(r["group"],r["case"],r["arm"],r["budget"]):r for r in rr}
  base=[r for r in rr if r["arm"]=="potion" and r["budget"]==4000]
  adaptive=[ix[(r["group"],r["case"],"profile_strict",512)] if r["profile_match"] else r for r in base]
  def metrics(data):
   return dict(n=len(data),r1=statistics.mean(r["rank"]==1 for r in data),r5=statistics.mean(r["rank"] is not None and r["rank"]<=5 for r in data),
               context_recall=statistics.mean(r["recall"] for r in data),mean_tokens=statistics.mean(r["tokens"] for r in data))
  result["by_kind"][kind]={"baseline_potion4k":metrics(base),"gated_profile512_else_potion4k":metrics(adaptive),
    "gated_n":sum(r["profile_match"] for r in base),
    "fixed_modes":{f'{arm}-{budget}':metrics([r for r in rr if r["arm"]==arm and r["budget"]==budget]) for arm in ("rules","hash","potion","profile_fusion","profile_strict") for budget in (512,1000,4000)},
    "paired_variants":{v:{arm:metrics([r for r in rr if r["variant"]==v and r["arm"]==arm and r["budget"]==1000]) for arm in ("rules","hash","potion","profile_fusion","profile_strict")} for v in sorted({r["variant"] for r in rr})}}
 Path(a.out).write_text(json.dumps(result,indent=2)+"\n")
 print("rows",len(rows),"parity",d["parity"],"overruns",result["budget_overruns"],"foreign",result["foreign"])
if __name__=="__main__":main()
