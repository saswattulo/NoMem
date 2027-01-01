"""Read independent LongMemEval question metadata only; no retrieval or QA."""
import argparse,json,re
from collections import Counter,defaultdict
from pathlib import Path
from organize import route,COUNT,REL
from v2 import route_v2

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    items=json.loads(Path(a.data).read_text())
    by=defaultdict(Counter)
    for item in items:
        q=item["question"];cat=item["question_type"];c=by[cat]
        c["questions"]+=1
        # LongMemEval stores user/assistant roles, not a trusted named-speaker
        # index. Never infer a named identity from arbitrary colon prefixes.
        c["native_fallback"]+=route_v2(q,[])[0]=="native"
        c["explicit_count_cue"]+=bool(COUNT.search(q))
        c["relational_cue"]+=bool(REL.search(q))
        c["first_person_cue"]+=bool(re.search(r"\b(?:I|my|me|mine|we|our|us)\b",q,re.I))
    total=Counter()
    for c in by.values():total.update(c)
    result=dict(questions_by_type={k:dict(c) for k,c in sorted(by.items())},total=dict(total),
                uses_trusted_named_speaker_metadata=False,api_calls=0,api_cost_usd=0,
                limitation="Applicability only; no contexts, evidence recall or judged QA evaluated.")
    Path(a.out).write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result["total"],indent=2))
if __name__=="__main__":main()
