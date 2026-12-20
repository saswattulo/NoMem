"""Report paired local-model judge results and blinded assistant rubric audit.

Case IDs derive from qid + variant. The reviewer sees shuffled opaque case
IDs, question, reference answer/rubric and generated answer, without variant,
retrieval metrics or local judge verdict. This supplements, not replaces, the
official strong-model judge. Labels are in audit.jsonl.
"""
import argparse, hashlib, json, statistics as st
from pathlib import Path

def rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
def case(r):
    return hashlib.sha256((r['qid']+'|'+r['system']+'|qa-audit-20261220').encode()).hexdigest()[:10]
def main():
    p=argparse.ArgumentParser();p.add_argument('--contexts',required=True);p.add_argument('--results',required=True);p.add_argument('--audit',required=True);p.add_argument('--out',required=True);p.add_argument('--configs',default='native1000,cost4000,oracle');a=p.parse_args()
    configs=a.configs.split(',');context=rows(a.contexts);res=rows(a.results);audit={r['case']:r for r in rows(a.audit)}
    sets=[{r['qid'] for r in res if r['system']==s and case(r) in audit} for s in configs]
    paired=set.intersection(*sets)
    def mean(x):return st.fmean(x) if x else None
    def percent(x):return 100*mean(x) if x else None
    context_results={}
    for s in sorted({r['system'] for r in context}):
        z=[r for r in context if r['system']==s]
        context_results[s]=dict(n=len(z),n_answerable=sum(not r['abstention'] for r in z),recall=percent([r['evidence_in_context'] for r in z if r['evidence_in_context'] is not None]),avg_tokens=mean([r['context_tokens'] for r in z]),median_retrieval_ms=st.median([r['retrieval_ms'] for r in z if r['retrieval_ms'] is not None]) if s!='oracle' else None)
    def quality(z):
        rev=[audit[case(r)]['correct'] for r in z];loc=[r['correct'] for r in z]
        return dict(n=len(z),local_yes=sum(x is True for x in loc),local_invalid=sum(x is None for x in loc),audited_correct=sum(rev),local_accuracy=percent([x is True for x in loc]),audited_accuracy=percent(rev),
          agreement=percent([x==y for x,y in zip(loc,rev)]),false_positive=sum(x is True and not y for x,y in zip(loc,rev)),false_negative=sum(x is False and y for x,y in zip(loc,rev)),
          avg_context_tokens=mean([r['context_tokens'] for r in z]),avg_actual_prompt_tokens=mean([r['reader_usage']['prompt_tokens'] for r in z]),context_recall=percent([r['evidence_in_context'] for r in z if r['evidence_in_context'] is not None]),avg_reader_seconds=mean([r['reader_s'] for r in z]),median_reader_seconds=st.median([r['reader_s'] for r in z]) if z else None,
          max_answer_truncated=sum(r['finish_reason']=='length' for r in z))
    final={'paired_questions':len(paired),'completed_results':len(res),'audited_rows':len(audit),'all_contexts':context_results,'variants':{}}
    for s in configs:
        z=[r for r in res if r['system']==s and r['qid'] in paired]
        final['variants'][s]={'overall':quality(z),'answerable':quality([r for r in z if not r['abstention']]),'abstention':quality([r for r in z if r['abstention']]),'by_type':{t:quality([r for r in z if r['type']==t and not r['abstention']]) for t in sorted({r['type'] for r in z if not r['abstention']})}}
    (Path(a.out)).write_text(json.dumps(final,indent=2))
    for s,v in final['variants'].items(): print(s,v['overall'])
if __name__=='__main__':main()
