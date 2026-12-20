import json, re
from collections import Counter
D=json.load(open('/tmp/fa/locomo_fa.json')); B=json.load(open('/tmp/fa/buckets.json'))
data=json.load(open('/home/user/NoMem/benchmarks/data/locomo10.json'))
STOP=set("the a an of to in on and or for with at by is was were be i my me you your it its this that from as are has have had did do does what when where who how which".split())
def st(w):
    for suf in ("ing","ed","es","s","ly"):
        if w.endswith(suf) and len(w)-len(suf)>=3: return w[:-len(suf)]
    return w
def words(s): return {st(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w)>2}
order={}
for ci,s in enumerate(data):
    conv=s['conversation']; seq=[]
    n=1
    while f'session_{n}' in conv:
        seq+=conv[f'session_{n}']; n+=1
    for i,t in enumerate(seq):
        order[(ci,t['dia_id'])]=(seq[i-1] if i>0 else None, seq[i+1] if i+1<len(seq) else None, t)
stats=Counter()
for r in D:
    if not (r['correct'] is False and B[r['qid']].startswith('B')): continue
    ci=int(r['qid'].split('-')[0]); q=words(r['q'])
    for e in r['ev']:
        if e['rank'] is not None: continue
        prev,nxt,t=order[(ci,e['dia'])]
        stats['missing']+=1
        own = bool(q & words(t['text']))
        cap = bool(t.get('blip_caption')) and bool(q & words(t.get('blip_caption','')))
        pv = prev is not None and bool(q & words(prev['text']))
        nx = nxt is not None and bool(q & words(nxt['text']))
        stats['own text shares a word']+=own
        if not own:
            stats['no own overlap']+=1
            stats['  caption shares a word']+=cap
            stats['  previous turn shares a word']+=pv
            stats['  next turn shares a word']+=nx
            stats['  prev or next or caption']+= (pv or nx or cap)
            stats['  none at all']+= not (pv or nx or cap)
            stats['  very short turn (<12 words)']+= len(t['text'].split())<12
for k,v in stats.items(): print(f'{k:35s}{v}')
