"""Synthetic, explicitly structured records; no claims on conversational extraction."""
from collections import Counter
from dataclasses import replace
import argparse,json,random
from pathlib import Path
from structured_events import Observation,completed_count

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    rng=random.Random(7192027);result=Counter()
    for i in range(120):
        # Ground truth finalized occurrence table generated first. Same ID
        # in different sources means distinct occurrence. Repeated mentions
        # and prior versions are not additional events.
        truth=[(ns,str(j),rng.choice(["completed","planned","cancelled"])) for ns in ("calendar","crm","service") for j in range(rng.randint(2,9))]
        obs=[]
        for ns,event,state in truth:
            latest=Observation("tenant-A","allowed",ns,event,"target","meeting",2,state)
            obs.extend([replace(latest,rev=0,state="planned"),replace(latest,rev=1,state=rng.choice(["planned","completed","cancelled"]))])
            obs.extend([latest]*rng.randint(1,4))
        obs.extend([Observation("tenant-B","allowed","calendar","private","target","meeting",2,"completed"),
                    Observation("tenant-A","denied","calendar","private","target","meeting",2,"completed"),
                    Observation("tenant-A","allowed","calendar","other-kind","target","trip",2,"completed"),
                    Observation("tenant-A","allowed","calendar","other-person","other","meeting",2,"completed")])
        rng.shuffle(obs)
        expected=sum(s=="completed" for _,_,s in truth)
        kw=dict(user="tenant-A",sessions={"allowed"},subject="target",kind="meeting")
        got=completed_count(obs,**kw,complete_coverage=True)
        result["fully_identified_cases"]+=1;result["exact_matches"]+=got["exact"]==expected
        result["observations"]+=len(obs)
        # Additional cases with ambiguity injected, input scope unchanged.
        amb=[Observation("tenant-A","allowed","calendar",None,"target","meeting",2,"completed"),
             Observation("tenant-A","allowed",None,"missing-ns","target","meeting",2,"completed")]
        for extra in amb:
            result["ambiguous_cases"]+=1;result["ambiguous_abstentions"]+=completed_count(obs+[extra],**kw,complete_coverage=True)["exact"] is None
        target=next(o for o in obs if o.user=="tenant-A" and o.session=="allowed" and o.subject=="target" and o.kind=="meeting" and o.rev==2)
        conflicting=replace(target,state="cancelled" if target.state!="cancelled" else "completed")
        result["ambiguous_cases"]+=1;result["ambiguous_abstentions"]+=completed_count(obs+[conflicting],**kw,complete_coverage=True)["exact"] is None
        result["incomplete_coverage_cases"]+=1;result["incomplete_coverage_abstentions"]+=completed_count(obs,**kw,complete_coverage=False)["exact"] is None
    result["api_cost_usd"]=0
    Path(a.out).write_text(json.dumps(dict(result),indent=2)+"\n");print(json.dumps(dict(result),indent=2))
if __name__=="__main__":main()
