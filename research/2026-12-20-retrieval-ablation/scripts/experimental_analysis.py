"""Aggregate offline experiments. Tune budget heuristic only on even LoCoMo groups."""
import argparse,csv,json,statistics as st,itertools,random
from pathlib import Path
import numpy as np
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l]
def avg(a):return st.fmean(a)
def metrics(ms):
    return {k:round(avg([x[k] for x in ms])*(100 if k in ('recall','all','any') else 1),4) for k in ('recall','all','any','tokens','ms') if k in ms[0]}
def summarize(data):
    results=[]
    for dataset,a in data.items():
        for split,b in [('all',a)]+([('dev',[x for x in a if x['group']%2==0]),('holdout',[x for x in a if x['group']%2])] if dataset=='locomo' else [])+[(c,[x for x in a if x['category']==c]) for c in sorted({x['category'] for x in a})]:
            for section in ('build','pack'):
                for key in b[0][section]:
                    method,budget=key.split(':');ms=[x[section][key] for x in b]
                    r=dict(dataset=dataset,split=split,n=len(b),section=section,method=method,budget=int(budget),**metrics(ms))
                    if section=='build':
                        r['retrieved']=round(avg([x['retrieved'] for x in ms]),2);r['recent']=round(avg([x['recent'] for x in ms]),2)
                    results.append(r)
    return results
def select_budget(r,p):
    # Fixed grid of query-only policies; no answer, category or evidence labels at inference.
    base,high,threshold,rule=p
    lowmargin=r['margin']<=threshold
    complex_=r['complex']
    if rule=='margin':raise_=lowmargin
    elif rule=='complex':raise_=complex_
    elif rule=='either':raise_=lowmargin or complex_
    elif rule=='both':raise_=lowmargin and complex_
    elif rule=='long':raise_=r['query_words']>=threshold
    else:raise ValueError(rule)
    return high if raise_ else base
def perf(a,p):
    bs=[select_budget(r,p) for r in a]
    m=metrics([r['pack'][f'rank:{b}'] for r,b in zip(a,bs)])
    return dict(**m,budget=round(avg(bs),2),distribution={str(b):bs.count(b) for b in sorted(set(bs))})
def fixed(a,b):return metrics([r['pack'][f'rank:{b}'] for r in a])
def mix(a,target):
    choices=[(b,fixed(a,b)) for b in (500,1000,2000,4000,8000)]
    for (b1,m1),(b2,m2) in zip(choices,choices[1:]):
        if m1['tokens']<=target<=m2['tokens']:
            w=(target-m1['tokens'])/(m2['tokens']-m1['tokens'])
            return {'low':b1,'high':b2,'high_probability':w,'recall':m1['recall']+(m2['recall']-m1['recall'])*w,'all':m1['all']+(m2['all']-m1['all'])*w}
    return None
def policies():
    for base,high in itertools.combinations((500,1000,2000,4000,8000),2):
        for rule in ('margin','complex','either','both','long'):
            for threshold in ([0] if rule=='complex' else [5,7,9,11,13] if rule=='long' else [.02,.05,.1,.15,.2,.3,.4]):
                yield (base,high,threshold,rule)
def adaptive(data):
    train=[r for r in data['locomo'] if r['group']%2==0]
    hold=[r for r in data['locomo'] if r['group']%2]
    sets={'dev':train,'holdout':hold,'longmemeval':data.get('longmemeval',[])}
    pool=[(p,perf(train,p)) for p in policies()]
    out=[]
    for cap in (1000,1500,2000,2500,3000):
        opts=[(p,m) for p,m in pool if m['tokens']<=cap]
        p,m=max(opts,key=lambda pm:(pm[1]['recall'],-pm[1]['tokens']))
        record={'dev_target':cap,'policy':p,'evaluation':{}}
        for name,arr in sets.items():
            if arr:
                pol=perf(arr,p);record['evaluation'][name]={'n':len(arr),'policy':pol,'random_budget_match':mix(arr,pol['tokens']),'fixed':{b:fixed(arr,b) for b in (500,1000,2000,4000,8000)}}
        out.append(record)
    return out
def boot_diff(a,kind,k1,k2,n=3000,cluster=True):
    # Paired cluster bootstrap for LoCoMo conversations; independent questions on LME.
    rng=random.Random(20261220)
    groups={}
    for row in a:
        groups.setdefault(row['group'] if cluster else row['qid'],[]).append(100*(row[kind][k2]['recall']-row[kind][k1]['recall']))
    group_values=[(sum(x),len(x)) for x in groups.values()]
    sims=[]
    for _ in range(n):
        draw=rng.choices(group_values,k=len(group_values));sims.append(sum(x[0] for x in draw)/sum(x[1] for x in draw))
    return dict(delta=sum(x[0] for x in group_values)/sum(x[1] for x in group_values),ci95=[float(x) for x in np.quantile(sims,[.025,.975])],clusters=len(groups))
def main():
    p=argparse.ArgumentParser();p.add_argument('--locomo',required=True);p.add_argument('--lme');p.add_argument('--out',required=True);a=p.parse_args()
    data={'locomo':rows(a.locomo)}
    if a.lme:data['longmemeval']=rows(a.lme)
    d=Path(a.out);d.mkdir(parents=True,exist_ok=True)
    result=summarize(data)
    with (d/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in result for k in r)));writer.writeheader();writer.writerows(result)
    ad=adaptive(data);(d/'adaptive.json').write_text(json.dumps(ad,indent=2))
    ci={ds:{f'{k1}__{k2}':boot_diff(r,kind,k1,k2,cluster=ds=='locomo') for kind,k1,k2 in [('build','default:1000','deep:1000'),('build','default:4000','deep:4000'),('build','default:4000','deep_archive90:4000'),('pack','rank:1000','mmr:1000'),('pack','rank:4000','mmr:4000')]} for ds,r in data.items()}
    (d/'bootstrap.json').write_text(json.dumps(ci,indent=2))
    for e in ad:
        print('target',e['dev_target'],'policy',e['policy'])
        for name,b in e['evaluation'].items():
            print(name,b['n'],'recall',round(b['policy']['recall'],2),'tokens',round(b['policy']['tokens']),'random matched',round(b['random_budget_match']['recall'],2) if b['random_budget_match'] else None,'split',b['policy']['distribution'])
    print('CI',json.dumps(ci))
if __name__=='__main__':main()
