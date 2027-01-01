"""New authored fixtures after v1 diagnosis; report v1 and v2, no QA."""
import argparse,json,random
from pathlib import Path
from collections import defaultdict,Counter
from itertools import combinations
from organize import Block,route
from v2 import route_v2,strict_event_links
from events import event_links
# New names and held-out grammatical forms are disjoint from v1.
NAMES=[("Sofia","Callum"),("Nia","Elian"),("Ren","Alia"),("Kavya","Dev"),("Ivy","Omar"),("Maya Singh","Maya"),("Kim","Arun"),("Rhea","Pavel")]
TEMPLATES={
 "aggregation":[
 "Name the festivals {A} attended.",
 "Identify the initiatives {A} supported.",
 "Show me all the recipes {A} saved.",
 "Provide the destinations {A} traveled to.",
 "Tell me the organizations {A} volunteered with.",
 "Give me the workshops {A} completed.",
 "Name {A}'s pets.",
 "Which instruments does {A} play?",
 "What kinds of training has {A} had?",
 "List all awards {A} received.",
 "Identify the charities {A} donated to.",
 "What are {A}'s favorite foods?",
 ],
 "count":[
 "How many seminars did {A} attend?",
 "Count the hikes {A} completed.",
 "What is the number of appointments {A} booked?",
 "How many recipes did {A} try?",
 "Tell me the number of towns {A} explored.",
 "In total, how many interviews did {A} give?",
 ],
 "relation":[
 "Name the friends {A} and {B} both know.",
 "Compare the jobs {A} and {B} chose.",
 "Which courses did {A} and {B} take together?",
 "Identify the differences between {A} and {B}.",
 "Who gave {A} the guitar?",
 "Tell me the experiences {A} shared with {B}.",
 ],
 "ambiguous":[
 "Name the restaurant {A} visits every Friday.",
 "Identify the city {A} lived in.",
 "How many months was {A} abroad?",
 "Show me the book {A} recommended.",
 "Tell me what {A} did next.",
 "Give me the reason {A} left.",
 "Name the event {A} was describing.",
 "What is the main concern of {A}?",
 "Name the place {A} visits.",
 "What does {A} know?",
 ],
}
def cases():
    for n,(a,b) in enumerate(NAMES,1):
        k=f"GX-{400+n}";j=f"GX-{500+n}"
        yield "consistent_id_date",[(a,f"appointment ID {k} attended on 2026-08-15",1),(a,f"appointment ref {k} was finished on 2026-08-15",1),(a,f"appointment ID {j} completed on 2026-08-15",2)]
        yield "consistent_id_no_date",[(a,f"booking ID {k} completed",1),(a,f"booking ref {k} confirmed completion",1)]
        yield "conflicting_global_date",[(a,f"run ID {k} completed on 2026-08-15",1),(a,f"run ID {k} completed",1),(a,f"run ID {k} completed on 2026-08-16",2)]
        yield "conflicting_polarity",[(a,f"meeting ID {k} was scheduled",None),(a,f"meeting ID {k} completed",1),(a,f"meeting reference {k} finished",1)]
        yield "same_date_no_id",[(a,"attended a coding event on 2026-08-15",1),(a,"attended a coding event on 2026-08-15",2)]
        yield "identical_no_date",[(a,"I went jogging",1),(a,"I went jogging",2),(a,"I went jogging",3)]
        yield "multiple_ids_contaminate",[(a,f"ticket ID {k} and ticket ID {j} were discussed",None),(a,f"ticket ID {k} closed",1),(a,f"ticket ref {k} resolved",1)]
        yield "cross_speaker_known_same",[(a,f"workout ID {k} completed",1),(b,f"workout ID {k} completed",1)]
        yield "different_kind_same_identifier",[(a,f"order ID {k} complete",1),(a,f"event ID {k} complete",2)]
        yield "paraphrases_no_id",[(a,"the orchestra rehearsal went well",1),(a,"we had a good rehearsal with the orchestra",1)]
        # Deliberately indistinguishable IDs within apparent namespace: no
        # deterministic text-only method can prove identity when IDs reused.
        yield "ambiguous_id_reuse",[(a,f"case ID {k} for clinic intake completed",1),(a,f"case ID {k} for insurance claim completed",2)]
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    routes=defaultdict(Counter)
    for kind,ts in TEMPLATES.items():
        correct=kind if kind in ("aggregation","count") else "native"
        for t in ts:
            for x,y in NAMES:
                q=t.format(A=x,B=y)
                for label,fn in (("v1",route),("v2",route_v2)):
                    got,_=fn(q,[x,y]);routes[kind,label].update(n=1,correct=int(got==correct),unsafe_activation=int(correct=="native" and got!="native"))
    events=defaultdict(Counter);family=defaultdict(Counter)
    for name,raw in cases():
        bb=[Block(i,s,i*1000,t,t) for i,(s,t,_) in enumerate(raw)]
        truth={p for p in combinations(range(len(raw)),2) if raw[p[0]][2] is not None and raw[p[0]][2]==raw[p[1]][2]}
        for m,pred in (("v1",event_links(bb)["strong_id"]),("v2",strict_event_links(bb))):
            c=Counter(fixtures=1,gold_pairs=len(truth),predicted=len(pred),tp=len(pred&truth),fp=len(pred-truth),fn=len(truth-pred))
            events[m].update(c);family[name,m].update(c)
    def fmt(x):
        d=dict(x);d["precision"]=x["tp"]/x["predicted"] if x["predicted"] else None;d["recall"]=x["tp"]/x["gold_pairs"] if x["gold_pairs"] else None;return d
    r=dict(routing={k:{m:dict(routes[k,m]) for m in ("v1","v2")} for k in TEMPLATES},
           events={k:fmt(x) for k,x in events.items()},
           event_families={s:{m:fmt(family[s,m]) for m in ("v1","v2")} for s in sorted({s for s,m in family})},api_cost_usd=0)
    Path(a.out).write_text(json.dumps(r,indent=2)+"\n");print(json.dumps({"routing":r["routing"],"events":r["events"]},indent=2))
if __name__=="__main__":main()
