"""Summarize depth/reranking trials and optional corpus length distribution."""
import argparse,csv,json,statistics as s
from pathlib import Path
import numpy as np
from experimental_analysis import rows,boot_diff

def write(path,a):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in a for k in r)));w.writeheader();w.writerows(a)
def mean(x):return s.fmean(x)
def p(x,t):return float(np.quantile(x,t))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--depth',required=True);ap.add_argument('--rerank',required=True);ap.add_argument('--locomo',required=True);ap.add_argument('--lme',required=True);ap.add_argument('--out',required=True);ap.add_argument('--lengths',action='store_true');a=ap.parse_args()
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    depths=rows(a.depth); reranks=rows(a.rerank); ds=[]
    for k in depths[0]['results']:
        pool,depth=map(int,k.split(':'))
        for b in (2000,4000,8000,16000):
            z=[r['results'][k] for r in depths]
            ds.append(dict(pool=pool,depth=depth,budget=b,n=len(z),search_recall=100*mean([r['search_recall'] for r in z]),search_median_ms=s.median([r['search_ms'] for r in z]),candidates=mean([r['candidates'] for r in z]),packed_recall=100*mean([r[str(b)]['recall'] for r in z]),packed_all=100*mean([r[str(b)]['all'] for r in z]),packed_tokens=mean([r[str(b)]['tokens'] for r in z])))
    write(out/'depth_packed.csv',ds);ds=[]
    for k in depths[0]['build']:
        depth,b=map(int,k.split(':'))
        z=[r['build'][k] for r in depths]
        ds.append(dict(depth=depth,budget=b,n=len(z),recall=100*mean([r['recall'] for r in z]),all=100*mean([r['all'] for r in z]),tokens=mean([r['tokens'] for r in z]),retrieved=mean([r['retrieved'] for r in z]),recent=mean([r['recent'] for r in z]),build_median_ms=s.median([r['ms'] for r in z]),search_plus_build_median_ms=s.median([r['build'][k]['ms']+r['results'][f'100:{depth}']['search_ms'] for r in depths])))
    write(out/'depth_native.csv',ds)
    re=[]
    for d in (0,10,20,50):
        z=[r['results'][str(d)] for r in reranks]
        for b in (500,1000,2000,4000):
            re.append(dict(method=f'always_{d}',n=len(z),budget=b,rerank_fraction=int(d>0),search_r10=100*mean([r['r10'] for r in z]),recall=100*mean([r[str(b)]['recall'] for r in z]),all=100*mean([r[str(b)]['all'] for r in z]),tokens=mean([r[str(b)]['tokens'] for r in z]),mean_added_ms=mean([r['rerank_ms'] for r in z]),median_added_ms=s.median([r['rerank_ms'] for r in z]),p95_added_ms=p([r['rerank_ms'] for r in z],.95)))
    for d in (10,20,50):
        for t in (.05,.1,.15,.2):
            z=[r['results'][str(d) if r['margin']<t else '0'] for r in reranks]
            for b in (500,1000,2000,4000):
                re.append(dict(method=f'conditional_{d}_margin_{t}',n=len(z),budget=b,rerank_fraction=mean([r['margin']<t for r in reranks]),search_r10=100*mean([r['r10'] for r in z]),recall=100*mean([r[str(b)]['recall'] for r in z]),all=100*mean([r[str(b)]['all'] for r in z]),tokens=mean([r[str(b)]['tokens'] for r in z]),mean_added_ms=mean([r['rerank_ms'] for r in z]),median_added_ms=s.median([r['rerank_ms'] for r in z]),p95_added_ms=p([r['rerank_ms'] for r in z],.95)))
    write(out/'rerank_summary.csv',re)
    ci={ds:{str(b):boot_diff(data,'pack',f'rank:{b}',f'cost:{b}',cluster=ds=='locomo') for b in (500,1000,2000,4000)} for ds,data in [('locomo',rows(a.locomo)),('longmemeval',rows(a.lme))]}
    (out/'cost_packing_bootstrap.json').write_text(json.dumps(ci,indent=2))
    if a.lengths:
        from experimental_ablation import loc,lme
        from locomo_text import turn_text
        from nomem import ApproxCounter
        counter=ApproxCounter()
        lc=json.loads(loc.DEFAULT_DATA.read_text());lm=lme.select(json.loads(lme.DEFAULT_DATA.read_text()),100)
        lt=[turn_text(t) for x in lc for k,ss in x['conversation'].items() if k.startswith('session_') and isinstance(ss,list) for t in ss if isinstance(t,dict) and 'speaker' in t]
        turns=[t for x in lm for ss in x['haystack_sessions'] for t in ss]
        stats={}
        for k,v in [('locomo_all',lt),('lme_all',[t['content'] for t in turns]),('lme_user',[t['content'] for t in turns if t['role']=='user']),('lme_assistant',[t['content'] for t in turns if t['role']=='assistant'])]:
            z=np.array([counter.count(t) for t in v]);stats[k]=dict(n=len(z),mean=float(z.mean()),p50=p(z,.5),p90=p(z,.9),p95=p(z,.95),p99=p(z,.99),gt250=float((z>250).mean()))
        (out/'length_distribution.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
