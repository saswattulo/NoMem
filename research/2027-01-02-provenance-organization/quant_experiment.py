"""Authored synthetic mention tests and real gold turn applicability, not QA."""
import argparse,json,random,re
from decimal import Decimal
from collections import Counter
from pathlib import Path
from quant import extract
from organize import route_v2

def fixtures():
    rng=random.Random(20270102);out=[]
    # Explicit positive utterances and context-positive multi-sentence user
    # self reports. Each positive has exactly one intended numeric mention.
    for i in range(120):
        n=rng.randrange(1,500);c=("USD","EUR","INR")[i%3];a=("spent","paid","earned","raised")[i%4]
        if i%3==0:s=f"I {a} {c} {n}.",a,Decimal(n),c
        elif i%3==1:s=f"I attended {n} events.","attended",Decimal(n),"events"
        else:s=f"I walked {n} km.","walked",Decimal(n),"km"
        t,a,v,u=s
        out.append(("standalone","user",t,(a,v,u)))
        out.append(("context_positive","user","Here is an update. "+t,(a,v,u)))
        for family,role,b in [
            ("assistant","assistant",t),("quoted","user",'"'+t+'"'),
            ("fiction","user","This is a fictional example. "+t),
            ("retraction","user",t+" That was not true."),
            ("conditional","user","If things go well, "+t),
            ("roleplay","user","Pretend this is my diary. "+t),
            ("negation","user",t.replace("I ","I never ",1)),
            ("approx","user",re.sub(r"\b"+str(n)+r"\b","about "+str(n),t,count=1)),
        ]:out.append((family,role,b,None))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True);p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rr=fixtures();res={}
    for mode in ("strict","sentence"):
        fs={};tot=Counter()
        for i,(family,role,t,expected) in enumerate(rr):
            got=extract(i,role,t,mode=mode);actual=[(m.action,m.value,m.unit) for m in got]
            for m in got:assert m.source_id==i and 0<=m.span[0]<m.span[1]<=len(t)
            c=fs.setdefault(family,Counter());c["n"]+=1
            hit=expected is not None and actual==[expected]
            c["tp"]+=hit;c["fp"]+=bool(actual) and not hit;c["fn"]+=expected is not None and not hit;c["tn"]+=expected is None and not actual
        for c in fs.values():tot.update(c)
        res[mode]=dict(tot,precision=tot["tp"]/(tot["tp"]+tot["fp"]),recall=tot["tp"]/(tot["tp"]+tot["fn"]),families=fs)
    m=json.loads(a.manifest.read_text());sel=set(m["selected"])
    d=json.loads(a.data.read_text());items=[x for x in d if x["question_id"] in sel and route_v2(x["question"])=="quantitative"]
    real=Counter()
    for x in items:
        real["quantitative_questions"]+=1
        flags={mode:False for mode in ("strict","sentence")}
        for ts in x["haystack_sessions"]:
            for i,t in enumerate(ts):
                if not t.get("has_answer"):continue
                real["gold_turns"]+=1;real["gold_user_turns"]+=t["role"]=="user"
                for mode in flags:
                    got=extract(i,t["role"],t["content"],mode=mode)
                    real[mode+"_gold_turns_with_mentions"]+=bool(got)
                    real[mode+"_mentions"]+=len(got);flags[mode]|=bool(got)
        for mode,flag in flags.items():real[mode+"_questions_with_mentions"]+=flag
    payload=dict(authored_fixtures=len(rr),synthetic=res,real_gold_turn_applicability=real,api_cost_usd=0,
       gate={mode:r["precision"]>=.98 and r["recall"]>=.70 for mode,r in res.items()})
    a.out.write_text(json.dumps(payload,indent=2)+"\n");print(json.dumps(payload,indent=2))
if __name__=="__main__":main()
