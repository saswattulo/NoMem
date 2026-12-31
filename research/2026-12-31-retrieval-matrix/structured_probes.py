"""Synthetic, hand-labelled probes for event-time, contradiction, multilingual retrieval.

These are illustrative engineering tests, NOT external benchmark scores.
No generative API is called and no user data is used.
"""
import argparse,json,re,sys
from datetime import datetime,timedelta,timezone
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from nomem import NoMem,ApproxCounter,HashingEmbedder,RetrievalConfig
from nomem.embed import Model2VecEmbedder
from nomem.temporal import find
from nomem.annotate import entities

UTC=timezone.utc
def ts(s):return datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp()

def as_of(history,attr,when):
    """Read-only event-validity experiment. Not transaction-time bitemporality."""
    r=[x for x in history if x["attribute"]==attr and x["subject"]=="user"
       and x["valid_from"]<=when and (x["valid_to"] is None or when<x["valid_to"])]
    if not r:return []
    if not any(x["multi"] for x in r):
        latest=max(x["valid_from"] for x in r);r=[x for x in r if x["valid_from"]==latest]
    return sorted({x["value"].casefold() for x in r})

SCENARIOS=[
 ("location", [("2024-01-01","I live in Pune."),("2024-03-01","I now live in Delhi.")],
  [("2023-12-31",[]),("2024-01-01",["pune"]),("2024-02-29",["pune"]),("2024-03-01",["delhi"]),("2024-04-01",["delhi"])]),
 ("location", [("2024-01-01","I live in Pune."),("2024-03-01","I now live in Delhi."),("2024-02-01","I live in Mumbai.")],
  [("2024-01-15",["pune"]),("2024-02-15",["mumbai"]),("2024-03-01",["delhi"])]),
 ("location", [("2024-03-01","I live in Delhi."),("2024-01-01","I live in Pune."),("2024-02-01","I live in Jaipur.")],
  [("2024-01-15",["pune"]),("2024-02-15",["jaipur"]),("2024-03-01",["delhi"])]),
 ("location", [("2024-03-01","I live in Delhi."),("2024-01-01","I live in Delhi.")],
  [("2024-01-15",["delhi"]),("2024-03-01",["delhi"])]),
 ("location", [("2024-01-01","I live in Pune."),("2024-02-01","I might move to Delhi someday.")],
  [("2024-02-02",["pune"])]),
 ("employer",[("2024-01-01","I work at Acme."),("2024-04-01","I now work at Globex.")],
  [("2024-02-01",["acme"]),("2024-04-01",["globex"]),("2024-05-01",["globex"])]),
 ("employer",[("2024-01-01","I work at Acme."),("2024-03-01","I don't work at Acme anymore.")],
  [("2024-02-01",["acme"]),("2024-04-01",[])]),
 ("location",[("2024-01-01","I live in Pune."),("2024-02-01","I don't live in Pune anymore.")],
  [("2024-01-15",["pune"]),("2024-03-01",[])]),
 ("location",[("2024-01-01","I live in Pune."),("2024-02-01","I live in Delhi."),("2024-03-01","I live in Pune again.")],
  [("2024-01-15",["pune"]),("2024-02-15",["delhi"]),("2024-03-15",["pune"])]),
 ("location",[("2024-01-01","I live in Pune."),("2024-02-01","My brother lives in Delhi.")],
  [("2024-03-01",["pune"])]),
 ("location",[("2024-01-01","I live in Pune."),("2024-01-01","I live in Delhi.")],
  [("2024-02-01",["delhi"])]),
 ("location",[("2024-01-01","I live in Pune."),("2024-04-01","I live in Delhi."),("2024-03-01","I don't live in Pune anymore.")],
  [("2024-02-01",["pune"]),("2024-03-15",[]),("2024-04-15",["delhi"])]),
]
def temporal_slots():
    rows=[]
    for ix,(attr,events,queries) in enumerate(SCENARIOS):
        m=NoMem(counter=ApproxCounter(),user_id=f"probe{ix}")
        for d,text in events:m.add("user",text,timestamp=ts(d))
        hist=m.fact_history();cur=sorted({x["value"].casefold() for x in m.facts() if x["attribute"]==attr})
        for d,gold in queries:
            g=sorted(gold);chosen=as_of(hist,attr,ts(d))
            rows.append(dict(case=ix,attribute=attr,at=d,expected=g,current_only=cur,
                             event_time=chosen,current_correct=cur==g,event_correct=chosen==g))
        assert all(x['valid_to'] is None or x['valid_to']>=x['valid_from'] for x in hist)
        m.close()
    return rows

# Distinct handcrafted controls and positives. Labels mean a competing
# personal fact should be flagged, not that one side is automatically true.
CONFLICT=[
 ("I live in Pune.","I now live in Delhi.",True),
 ("I work at Acme.","I now work at Globex.",True),
 ("I have two dogs.","I have three dogs now.",True),
 ("I am vegetarian.","I started eating chicken.",True),
 ("I am allergic to peanuts.","I'm not allergic to peanuts anymore.",True),
 ("I take aspirin.","I don't take aspirin anymore.",True),
 ("I enjoy chess.","I don't like chess anymore.",True),
 ("I own a red car.","I sold my red car.",True),
 ("I have one son.","I now have two sons.",True),
 ("I live in Pune.","I do not live in Pune anymore.",True),
 ("I work at Acme.","I don't work at Acme anymore.",True),
 ("I am vegan.","I'm no longer vegan.",True),
 ("I live in Pune.","My sister lives in Delhi.",False),
 ("I live in Pune.","I might move to Delhi next year.",False),
 ("I work at Acme.","I interviewed at Globex.",False),
 ("I work at Acme.","My friend works at Globex.",False),
 ("I love chess.","I also love tennis.",False),
 ("I have two dogs.","My cousin has three dogs.",False),
 ("I am allergic to peanuts.","I am allergic to shrimp too.",False),
 ("I live in Pune.","Imagine I lived in Delhi.",False),
 ("I am vegetarian.","My brother started eating chicken.",False),
 ("I work at Acme.","I visited Globex yesterday.",False),
 ("I live in Pune.","I live in Pune.",False),
 ("I enjoy jazz.","I enjoy classical music too.",False),
]
def conflict_probes():
    rows=[]
    for i,(a,b,expected) in enumerate(CONFLICT):
        m=NoMem(counter=ApproxCounter(),user_id=f"conf{i}")
        x=m.add("user",a,timestamp=ts("2024-01-01"));y=m.add("user",b,timestamp=ts("2024-03-01"))
        f=[r for r in m.conflicts() if {r["older_id"],r["newer_id"]}=={x.id,y.id}]
        m.close()
        rows.append(dict(case=i,expected=expected,flagged=bool(f),kinds=sorted({r["kind"] for r in f})))
    return rows

NUM=dict(one=1,two=2,three=3,four=4,five=5,six=6,seven=7,eight=8,nine=9,ten=10)
OFFSET=re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(days?|weeks?)\s+(later|after that|earlier|before that)\b",re.I)
AMBIG=re.compile(r"\b(if|might|could|maybe|perhaps|suppose|either|plan to|planning to)\b",re.I)
FIRST=re.compile(r"\b(i|my|we|our)\b",re.I)
def anchor_date(previous,current,same_scope=True):
    """Adjacent explicit-day anchors only, with abstention on ambiguity."""
    if not same_scope or AMBIG.search(previous) or AMBIG.search(current):return None
    matches=list(OFFSET.finditer(current))
    if len(matches)!=1:return None
    refs=[r for r in find(previous,ts("2024-12-01")) if not r.relative and 86000<=r.t_end-r.t_start<=86500]
    if len(refs)!=1 or len(find(previous,ts("2024-12-01")))!=1:return None
    if find(current,ts("2024-12-01")):return None
    # Same named subject or first-person speaker continuity.
    if not ((set(entities(previous))&set(entities(current))) or (FIRST.search(previous) and FIRST.search(current))):return None
    m=matches[0];n=NUM.get(m[1].lower(),0) if not m[1].isdigit() else int(m[1])
    if not 1<=n<=31:return None
    step=n*(7 if m[2].lower().startswith("week") else 1)
    if m[3].lower() in ("earlier","before that"):step=-step
    return (datetime.fromtimestamp(refs[0].t_start,UTC)+timedelta(days=step)).date().isoformat()

ANCHORS=[
 ("On 10 March 2024, Alice arrived.","Two days later, Alice went hiking.",True,"2024-03-12"),
 ("On 28 February 2024, I arrived.","Two days later, I left.",True,"2024-03-01"),
 ("I started the course on 30 December 2023.","One week later, I passed.",True,"2024-01-06"),
 ("On 1 March 2024, I finished the report.","One day earlier, I submitted a draft.",True,"2024-02-29"),
 ("On 15 June 2024, Priya traveled.","Three days after that, Priya returned.",True,"2024-06-18"),
 ("On 2 April 2024, I began training.","2 weeks later, I completed it.",True,"2024-04-16"),
 ("On 7 May 2024, Bob joined.","Three days before that, Bob applied.",True,"2024-05-04"),
 ("On 31 January 2024, I moved.","One day later, I unpacked.",True,"2024-02-01"),
 ("On 20 January 2024, I moved.","10 days later, I settled in.",True,"2024-01-30"),
 ("On 13 October 2024, I started.","Two weeks earlier, I interviewed.",True,"2024-09-29"),
 ("On 7 May 2024 and 12 May 2024, I traveled.","Two days later, I returned.",True,None),
 ("In May 2024, I traveled.","Two days later, I returned.",True,None),
 ("I traveled last Monday.","Two days later, I returned.",True,None),
 ("On 7 May 2024, Alice traveled.","Two days later, Bob returned.",True,None),
 ("On 7 May 2024, I traveled.","Two days later, I returned.",False,None),
 ("If I travel on 7 May 2024, I will hike.","Two days later, I might return.",True,None),
 ("On 7 May 2024, I traveled.","Two days later, I might return.",True,None),
 ("On 7 May 2024, I traveled.","Two days later or three days later, I returned.",True,None),
 ("I traveled to Delhi.","Two days later, I returned.",True,None),
 ("On 7 May 2024, I traveled.","60 days later, I returned.",True,None),
]
def anchors():
    rows=[]
    for i,(a,b,scope,expected) in enumerate(ANCHORS):
        native=find(b,ts("2024-12-01"))
        base=None if len(native)!=1 else datetime.fromtimestamp(native[0].t_start,UTC).date().isoformat()
        candidate=anchor_date(a,b,scope)
        rows.append(dict(case=i,expected=expected,native=base,candidate=candidate,
                         native_correct=base==expected,candidate_correct=candidate==expected))
    return rows

# Three attributes per language; same named person, analogous distractors.
# Exact queries and paraphrases were written before running. Cross-lingual
# is English with the same name; not an independent translation benchmark.
LANGS={
 "en":(["Nila lives in Pune.","Nila works at Acme.","Nila's pet is a cat."],
       ["Where does Nila live?","Where does Nila work?","What pet does Nila have?"],
       ["What is Nila's home city?","Who employs Nila?","Which animal is Nila keeping?"]),
 "es":(["Nila vive en Pune.","Nila trabaja en Acme.","Nila tiene un gato como mascota."],
       ["¿Dónde vive Nila?","¿Dónde trabaja Nila?","¿Qué mascota tiene Nila?"],
       ["¿Cuál es la ciudad de residencia de Nila?","¿Quién es el empleador de Nila?","¿Qué animal doméstico tiene Nila?"]),
 "hi":(["नीला पुणे में रहती है।","नीला एक्मे में काम करती है।","नीला के पास एक बिल्ली है।"],
       ["नीला कहाँ रहती है?","नीला कहाँ काम करती है?","नीला के पास कौन सा पालतू जानवर है?"],
       ["नीला का निवास शहर क्या है?","नीला का नियोक्ता कौन है?","नीला ने कौन सा जानवर पाला है?"]),
 "or":(["ନୀଲା ପୁଣେରେ ରହୁଛି।","ନୀଲା ଏକ୍ମେରେ କାମ କରୁଛି।","ନୀଲାର ଏକ ବିଲେଇ ଅଛି।"],
       ["ନୀଲା କେଉଁଠି ରହୁଛି?","ନୀଲା କେଉଁଠି କାମ କରୁଛି?","ନୀଲାର କେଉଁ ପୋଷା ପଶୁ ଅଛି?"],
       ["ନୀଲାର ବାସସ୍ଥାନ କେଉଁ ସହର?","ନୀଲାର ନିଯୁକ୍ତିଦାତା କିଏ?","ନୀଲା କେଉଁ ପଶୁ ପାଳିଛି?"]),
 "de":(["Nila wohnt in Pune.","Nila arbeitet bei Acme.","Nila hat eine Katze als Haustier."],
       ["Wo wohnt Nila?","Wo arbeitet Nila?","Welches Haustier hat Nila?"],
       ["Was ist Nilas Wohnort?","Wer beschäftigt Nila?","Welches Tier hält Nila?"]),
 "zh":(["妮拉住在浦那。","妮拉在艾克米公司工作。","妮拉养了一只猫。"],
       ["妮拉住在哪里？","妮拉在哪里工作？","妮拉养了什么宠物？"],
       ["妮拉的居住城市是什么？","妮拉的雇主是谁？","妮拉饲养了哪种动物？"]),
 "ar":(["تعيش نيلا في بونه.","تعمل نيلا في أكمي.","لدى نيلا قطة أليفة."],
       ["أين تعيش نيلا؟","أين تعمل نيلا؟","ما الحيوان الأليف لدى نيلا؟"],
       ["ما مدينة إقامة نيلا؟","من صاحب عمل نيلا؟","أي حيوان تربي نيلا؟"]),
}
# Distractors reuse localized fact syntax and additional names. The
# same-entity distractors are the two other attributes. English cross-script
# queries do not share the proper-name spelling; that is part of the task.
NAMES={"en":["Mira","Arun","Ravi","Leah"],"es":["Mira","Arun","Ravi","Leah"],"de":["Mira","Arun","Ravi","Leah"],"hi":["मीरा","अरुण","रवि","लीया"],"or":["ମୀରା","ଅରୁଣ","ରବି","ଲିଆ"],"zh":["米拉","阿伦","拉维","莉娅"],"ar":["ميرا","أرون","رافي","ليا"]}
SUBJECT={"en":"Nila","es":"Nila","de":"Nila","hi":"नीला","or":"ନୀଲା","zh":"妮拉","ar":"نيلا"}
def languages(model):
    emb=Model2VecEmbedder(model)
    rows=[]
    for lang,(facts,qs,para) in LANGS.items():
        for arm,embed in [("rules",None),("hashing",HashingEmbedder()),("potion",emb)]:
            mem=NoMem(counter=ApproxCounter(),embedder=embed,retrieval=RetrievalConfig(pool=30),user_id=f"{lang}-{arm}")
            gold=[]
            for idx,fact in enumerate(facts):
                gold.append(mem.add("user",fact,timestamp=ts("2024-01-01")+idx).id)
            for name in NAMES[lang]:
                for i,text in enumerate(facts):
                    mem.add("user",text.replace(SUBJECT[lang],name),timestamp=ts("2024-01-02")+i)
            for variant,queries in [("same",qs),("paraphrase",para),("english_cross",LANGS["en"][1])]:
                if lang=="en" and variant=="english_cross":continue
                for i,q in enumerate(queries):
                    ids=[m.id for m in mem.search(q,5)]
                    rows.append(dict(language=lang,arm=arm,variant=variant,attribute=i,
                                     rank=ids.index(gold[i])+1 if gold[i] in ids else None))
            mem.close()
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    result={"point_in_time":temporal_slots(),"conflicts":conflict_probes(),"event_anchors":anchors(),"languages":languages(a.model)}
    Path(a.out).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("temporal slots:",sum(r["current_correct"] for r in result["point_in_time"]),sum(r["event_correct"] for r in result["point_in_time"]),len(result["point_in_time"]))
    print("conflict TP/FN/FP/TN:",sum(r['expected'] and r['flagged'] for r in result['conflicts']),sum(r['expected'] and not r['flagged'] for r in result['conflicts']),sum(not r['expected'] and r['flagged'] for r in result['conflicts']),sum(not r['expected'] and not r['flagged'] for r in result['conflicts']))
    print("anchors:",sum(r["native_correct"] for r in result["event_anchors"]),sum(r["candidate_correct"] for r in result["event_anchors"]),len(result["event_anchors"]))
    for arm in ["rules","hashing","potion"]:
        for variant in ["same","paraphrase","english_cross"]:
            rr=[r for r in result["languages"] if r["arm"]==arm and r["variant"]==variant]
            print(arm,variant,"R1",sum(r["rank"]==1 for r in rr),"/",len(rr),"R5",sum(r["rank"] is not None for r in rr),"/",len(rr))
if __name__=="__main__":main()
