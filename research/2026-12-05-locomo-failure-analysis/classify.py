import json, re
from collections import Counter, defaultdict
D = json.load(open('/tmp/fa/locomo_fa.json'))
STOP=set("the a an of to in on and or for with at by is was were be i my me you your it its this that from as are has have had did do does what when where who how which".split())
def words(s): return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w)>2}
def bucket(r):
    a = r['audit']
    if a and a['error_type'] in ('HALLUCINATION','TEMPORAL_ERROR','ATTRIBUTION_ERROR','AMBIGUOUS','INCOMPLETE'):
        return 'A bad test answer'
    if not r['ev']: return 'E no usable evidence ids'
    if any(e['rank'] is None for e in r['ev']): return 'B evidence not in top 100'
    if not all(e['packed'] for e in r['ev']): return 'C found but not packed'
    return 'D in context, answer still wrong'
wrong=[r for r in D if r['correct'] is False]
print('total', len(D), 'wrong', len(wrong), 'J', round(100*sum(r['correct'] for r in D)/len(D),2))
c=Counter(bucket(r) for r in wrong); print(c)
bycat=defaultdict(Counter)
for r in wrong: bycat[r['cat']][bucket(r)]+=1
for k,v in bycat.items(): print(k, sum(v.values()), dict(sorted(v.items())))
# also correct questions buckets (for 'lucky')
print('correct-with-missing-evidence', Counter(bucket(r) for r in D if r['correct']))
# caption analysis among B and C
def cap_only(r):
    g=words(r['gold'])
    for e in r['ev']:
        if e['caption']:
            cw=words(e['caption']); tw=words(e['text'])
            if g & cw and not (g & tw): return True
    return False
for b in ['B evidence not in top 100','C found but not packed','D in context, answer still wrong']:
    rs=[r for r in wrong if bucket(r)==b]
    print(b, 'caption-only answer:', sum(cap_only(r) for r in rs), 'any evidence has image:', sum(any(e['caption'] for e in r['ev']) for r in rs))
# rank distribution for C: best rank of unpacked evidence
rk=[]
for r in wrong:
    if bucket(r)=='C found but not packed':
        rk.append(min(e['rank'] for e in r['ev'] if not e['packed']))
import statistics
print('C unpacked evidence ranks: n',len(rk),'<=10',sum(x<10 for x in rk),'10-20',sum(10<=x<20 for x in rk),'20-50',sum(20<=x<50 for x in rk),'50-100',sum(x>=50 for x in rk))
# how many hits packed typically
print('B: multi-evidence questions', sum(len(r['ev'])>1 for r in wrong if bucket(r).startswith('B')))
# B: word overlap of missing evidence with question
z=0;n=0
for r in wrong:
    if bucket(r).startswith('B'):
        for e in r['ev']:
            if e['rank'] is None:
                n+=1; z+= not (words(r['q']) & words(e['text']))
print('B missing evidence turns', n, 'sharing no content word with question', z)
json.dump({r['qid']:bucket(r) for r in D}, open('/tmp/fa/buckets.json','w'))
