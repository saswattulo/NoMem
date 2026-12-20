"""Exploratory, post-hoc single-case reader diagnostic; not a benchmark variant."""
import argparse, json
from pathlib import Path
from local_qa import request_chat,READER_PROMPT
def main():
    p=argparse.ArgumentParser();p.add_argument('--contexts',required=True);p.add_argument('--url',default='http://127.0.0.1:8080');p.add_argument('--out',required=True);a=p.parse_args()
    x=next(r for l in Path(a.contexts).read_text().splitlines() if (r:=json.loads(l))['qid']=='2698e78f' and r['system']=='oracle')
    ctx=x['context']
    cases={'unchanged':(ctx,READER_PROMPT),'newest_first':('\n'.join(reversed(ctx.splitlines())),READER_PROMPT),'latest_fact_instruction':(ctx,READER_PROMPT.replace('Use the question date for time calculations.','Use the question date for time calculations. When statements conflict about the current state, prefer the most recent dated statement.'))}
    out=[]
    for label,(text,template) in cases.items():
        prompt=template.format(context=text,date=x['question_date'],question=x['question'])
        answer,finish,u,t,secs=request_chat(a.url,prompt,96);out.append(dict(qid=x['qid'],variant=label,answer=answer,finish=finish,usage=u,seconds=secs))
    Path(a.out).write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
