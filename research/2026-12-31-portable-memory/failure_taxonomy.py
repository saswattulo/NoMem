"""Analyze baseline full LoCoMo audit without re-running retrieval or using raw cases."""
import argparse,collections,gzip,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument("--rows",required=True);p.add_argument("--out",required=True);a=p.parse_args()
 by=collections.defaultdict(collections.Counter)
 with gzip.open(a.rows,"rt") as f:
  for line in f:
   r=json.loads(line)
   if r["mode"]!="baseline":continue
   c=by[r["category"]];c["questions"]+=1
   if r["pack_n"]==r["gold_n"]:c["all_in_context"]+=1
   elif r["r200_n"]<r["gold_n"]:c["at_least_one_candidate_missing"]+=1
   else:c["all_candidates_but_packing_miss"]+=1
 result=dict(by)
 Path(a.out).write_text(json.dumps(result,indent=2)+"\n")
 print(json.dumps(result,indent=2))
if __name__=="__main__":main()
