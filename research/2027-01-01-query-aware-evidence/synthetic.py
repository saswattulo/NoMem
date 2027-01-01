"""Seeded, invented held-out templates and event pair controls.

No model answers or QA claims. No LoCoMo content or gold used for generation.
All results are aggregate only.
"""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json,random,statistics
from pathlib import Path
from organize import Block,MODES,route,order_blocks,assert_permutation,proximity,inversions
from events import event_links

# Different grammatical forms, deliberately including hard/ambiguous queries.
# A = explicit primary speaker, B = other known speaker.
TEMPLATES={
 "aggregation":[
 "What activities did {A} take part in?",
 "Which projects has {A} contributed to?",
 "List the classes {A} attended.",
 "What are {A}'s hobbies?",
 "Which places did {A} visit?",
 "What types of work does {A} do?",
 "Enumerate {A}'s accomplishments.",
 "What people has {A} met at conferences?",
 "Which children does {A} care for?",
 "What equipment and supplies did {A} collect?",
 "What achievements has {A} described?",
 "Name the books {A} read this year.",
 "Tell me all the trips {A} took.",
 "Give a list of the courses {A} completed.",
 ],
 "count":[
 "How many times did {A} visit the museum?",
 "How many meetings has {A} attended?",
 "What is the number of races {A} entered?",
 "Count the events {A} organized.",
 "How many classes did {A} take?",
 "How many appointments does {A} have?",
 "How many children does {A} have?",
 "Tell me the number of workshops {A} led.",
 "Count all of {A}'s trips.",
 "What was the number of tickets {A} closed?",
 "How many different teams has {A} joined?",
 "In total, how many concerts did {A} attend?",
 ],
 "relation":[
 "What do {A} and {B} have in common?",
 "Which activities did {A} and {B} both attend?",
 "How did {A}'s plans compare with {B}'s?",
 "How many events did {A} and {B} attend together?",
 "What did {B} tell {A} about the trip?",
 "Who introduced {A} to the group?",
 "What are the similarities between {A} and {B}?",
 "What does {A} know about {B}?",
 "Which projects did {B} and {A} complete respectively?",
 "How did {A} react to the plans {B} mentioned?",
 "What is the relationship between {A} and {B}?",
 "Which of them did {A} invite?",
 ],
 "ambiguous":[
 "Where did {A} go?",
 "When did {A} visit?",
 "What is {A}'s relationship status?",
 "How many years ago did {A} move?",
 "What happened next?",
 "How many hours does {A} work?",
 "What did they do after that?",
 "What is known about {A}?",
 "Which event changed {A}'s mind?",
 "What was {A}'s business?",
 "How much money did {A} save?",
 "Tell me about {A}.",
 "What did {A} do with friends?",
 "What has {A} said about life?",
 ],
}
NAMES=[("Ira","Meera"),("Owen","Priya"),("Ann Lee","Ann"),("Davi","Mika"),("Noor","Tariq"),("Eva","Liam"),("Mina","Jules"),("Asha","Ravi")]
def synthetic_order():
    rng=random.Random(2027010117);counts=defaultdict(Counter);rows=defaultdict(list)
    for kind, templates in TEMPLATES.items():
        expected=kind if kind in ("aggregation","count") else "native"
        for template in templates:
            for a,b in NAMES:
                q=template.format(A=a,B=b);speaker=[a,b,"Zara"]
                got,subject=route(q,speaker)
                counts[kind]["n"]+=1;counts[kind]["correct"]+=got==expected;counts[kind][got]+=1
                # 30 fixed-source blocks; gold across two speakers for relational
                # tasks; count evidence with chronological timestamps; do not
                # use IDs/gold during ordering.
                blocks=[Block(i, speaker[i%3],1000*(i+1),f"raw block {i}",f"raw block {i}") for i in range(30)]
                all_a=[x.id for x in blocks if x.speaker==a]
                all_b=[x.id for x in blocks if x.speaker==b]
                gold=set(rng.sample(all_a,4) if kind in ("aggregation","count") else rng.sample(all_a,2)+rng.sample(all_b,2))
                rng.shuffle(blocks)
                base=proximity([x.id for x in blocks],gold)
                for arm in MODES:
                    ordered=order_blocks(blocks,arm,q,speaker)
                    assert_permutation(blocks,ordered)
                    p=proximity([x.id for x in ordered],gold)
                    rows[kind,arm].append(dict(gap=p["gap"],delta=p["gap"]-base["gap"],changed=ordered!=blocks,
                                              inversions=inversions(ordered),gold_preserved=True))
    table={}
    for (kind,arm),rr in rows.items():
        table.setdefault(kind,{})[arm]=dict(n=len(rr),median_gap=statistics.median(x["gap"] for x in rr),
            mean_gap=statistics.mean(x["gap"] for x in rr),closer=sum(x["delta"]<0 for x in rr),farther=sum(x["delta"]>0 for x in rr),
            changed=sum(x["changed"] for x in rr),mean_inversions=statistics.mean(x["inversions"] for x in rr))
    return dict(routing={k:dict(v) for k,v in counts.items()},ordering=table)

# Each fixture family has known event-identity pairs. False positives matter
# more than coverage: none of these pair outputs are actual context deletions.
# IDs/speakers/text here are all invented.
def event_cases():
    for n,(a,b) in enumerate(NAMES,1):
        k=f"EV-{100+n}";j=f"EV-{200+n}"
        yield "explicit_same",[(a,f"meeting ID {k} completed on 2026-10-02",1),(a,f"I finished meeting ref {k} on 2026-10-02",1),(a,f"meeting ID {j} completed on 2026-10-02",2)]
        yield "repeat_different_dates",[(a,"I visited the library",1),(a,"I visited the library",2),(a,"I visited the library",3)]
        yield "same_date_distinct",[(a,"I had a meeting on 2026-10-02",1),(a,"I had a meeting on 2026-10-02",2)]
        yield "same_date_rementioned",[(a,"I went to the conference on 2026-10-02",1),(a,"I went to the conference on 2026-10-02",1)]
        yield "same_record_conflicting_dates",[(a,f"trip ID {k} happened on 2026-10-02",1),(a,f"trip ID {k} happened on 2026-10-03",2),(a,f"trip ID {k} happened",1)]
        yield "cross_speaker",[(a,f"event ID {k} completed on 2026-10-02",1),(b,f"event ID {k} completed on 2026-10-02",1)]
        yield "polarity_uncertain",[(a,f"visit ID {k} scheduled on 2026-10-02",None),(a,f"visit ID {k} cancelled",None),(a,f"visit ID {k} completed on 2026-10-02",1)]
        yield "multiple_ids",[(a,f"event ID {k} and event ID {j} discussed",None),(a,f"event ID {k} completed",1),(a,f"event ID {j} completed",2)]
        yield "different_kind",[(a,f"order ID {k} completed",1),(a,f"meeting ID {k} completed",2)]
        yield "no_id_paraphrase",[(a,"I attended a painting class at the studio",1),(a,"That studio painting class was fun",1),(a,"I visited a gallery",2)]
        yield "same_id_two_polarities",[(a,f"workout ID {k} completed",1),(a,f"workout ID {k} did not happen",None),(a,f"workout ID {k} logged after completion",1)]
        yield "id_only_missing_subject",[(None,f"trip ID {k} completed",1),(None,f"trip ID {k} completed",1)]

def synthetic_events():
    by=defaultdict(Counter);totals=defaultdict(Counter)
    for family,raw in event_cases():
        blocks=[Block(i,s,1000*(i+1),text,text) for i,(s,text,_) in enumerate(raw)]
        truth={tuple(sorted((i,j))) for i,j in combinations(range(len(raw)),2) if raw[i][2] is not None and raw[i][2]==raw[j][2]}
        pairs=len(list(combinations(raw,2)))
        out=event_links(blocks)
        for method,links in out.items():
            st=Counter(fixtures=1,pairs=pairs,gold_pairs=len(truth),predicted=len(links),tp=len(truth&links),fp=len(links-truth),fn=len(truth-links))
            by[family,method].update(st);totals[method].update(st)
    def finalize(x):
        x=dict(x)
        x["precision"]=x["tp"]/x["predicted"] if x["predicted"] else None
        x["recall"]=x["tp"]/x["gold_pairs"] if x["gold_pairs"] else None
        return x
    return dict(totals={k:finalize(x) for k,x in totals.items()},families={family:{m:finalize(by[family,m]) for m in totals} for family in sorted({f for f,m in by})})
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    result=dict(synthetic_order=synthetic_order(),synthetic_events=synthetic_events(),api_calls=0,api_cost_usd=0)
    Path(a.out).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"routing":result["synthetic_order"]["routing"],"events":result["synthetic_events"]["totals"]},indent=2))
if __name__=="__main__":main()
