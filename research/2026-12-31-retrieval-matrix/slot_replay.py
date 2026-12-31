"""Event-time replay diagnostic for as-of fact lookup; no production changes."""
import argparse,json,re
from pathlib import Path
from structured_probes import SCENARIOS,ts,as_of
from nomem import NoMem,ApproxCounter

# Distinguish the known failure cases (used for design) from new held-out
# authored scenarios. Lowercase trailing temporal adverbs are normalized
# only for location values. Capitalized proper names are preserved.
HOLDOUT=[
 ("location",[("2024-05-01","I live in Kochi."),("2024-01-01","I live in Kochi.")],
  [("2024-02-01",["kochi"]),("2024-05-02",["kochi"])]),
 ("location",[("2024-01-01","I live in Kochi."),("2024-05-01","I live in Surat."),("2024-03-01","I no longer live in Kochi.")],
  [("2024-02-01",["kochi"]),("2024-04-01",[]),("2024-06-01",["surat"])]),
 ("location",[("2024-01-01","I live in Jaipur."),("2024-02-01","I live in Bhopal."),("2024-04-01","I live in Jaipur again.")],
  [("2024-03-01",["bhopal"]),("2024-05-01",["jaipur"])]),
 ("location",[("2024-01-01","I live in Chandigarh."),("2024-02-01","I live in New Delhi now.")],
  [("2024-02-05",["new delhi"])]),
 ("employer",[("2024-02-01","I work at Globex."),("2024-01-01","I work at Acme.")],
  [("2024-01-15",["acme"]),("2024-02-15",["globex"])]),
 ("location",[("2024-01-01","I live in New Hope."),("2024-02-01","My friend lives in Boston.")],
  [("2024-04-01",["new hope"])]),
 ("location",[("2024-01-01","I live in Kottayam."),("2024-02-01","I might move to Lucknow.")],
  [("2024-04-01",["kottayam"])]),
 ("location",[("2024-01-01","I live in Agra."),("2024-02-01","I don't live in Agra anymore."),("2024-03-01","I live in Indore.")],
  [("2024-01-10",["agra"]),("2024-02-10",[]),("2024-03-10",["indore"])]),
]
def norm(row):
    value=row["value"]
    if row["attribute"]=="location":
        value=re.sub(r"\s+(?:again|now|currently)$","",value)
    return value.casefold()
def replay(attr,events,date,normalized=False):
    m=NoMem(counter=ApproxCounter())
    for i,(d,text) in sorted(enumerate(events),key=lambda x:(x[1][0],x[0])):
        if ts(d)<=ts(date):m.add("user",text,timestamp=ts(d))
    vals=sorted({norm(x) if normalized else x["value"].casefold() for x in m.facts() if x["attribute"]==attr})
    m.close()
    return vals
def run(scenarios,split):
    rows=[]
    for ix,(attr,events,queries) in enumerate(scenarios):
        mem=NoMem(counter=ApproxCounter())
        for d,text in events:mem.add("user",text,timestamp=ts(d))
        hist=mem.fact_history()
        cur=sorted({r['value'].casefold() for r in mem.facts() if r['attribute']==attr})
        for d,expected in queries:
            a=as_of(hist,attr,ts(d));b=replay(attr,events,d);c=replay(attr,events,d,True)
            rows.append(dict(split=split,case=ix,date=d,expected=sorted(expected),current=cur,interval=a,replay=b,replay_norm=c))
        mem.close()
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    rows=run(SCENARIOS,"design")+run(HOLDOUT,"new")
    Path(a.out).write_text(json.dumps(rows,indent=2)+"\n")
    for split in ("design","new"):
        rr=[r for r in rows if r['split']==split]; print(split,len(rr),{m:sum(r[m]==r['expected'] for r in rr) for m in ("current","interval","replay","replay_norm")})
        for r in rr:
            if r['replay_norm']!=r['expected']:print('remaining failure',r)
if __name__=="__main__":main()
