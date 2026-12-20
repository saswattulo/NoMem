import json, sys, os
from collections import Counter, defaultdict
D = {r['qid']: r for r in json.load(open('/tmp/fa/locomo_fa.json'))}
B = json.load(open('/tmp/fa/buckets.json'))
base = json.load(open('/tmp/fa/var_base.json'))
def allp(v): return bool(v['packed']) and all(v['packed'])
def frac(v): return sum(v['packed'])/len(v['packed']) if v['packed'] else 0
def r100(v): return sum(x is not None for x in v['rank'])/len(v['rank']) if v['rank'] else 0
cats = ['single-hop','multi-hop','temporal','open-domain']
print(f"{'variant':18s} ctxrecall  allEv  R@100 | wrongB->all  wrongC->all  wrongAnyFixed | correct-lost | by-cat ctxrecall")
for name in sys.argv[1:]:
    p = f'/tmp/fa/var_{name}.json'
    if not os.path.exists(p): continue
    v = json.load(open(p))
    qs = [q for q in v if v[q]['packed']]
    cr = 100*sum(frac(v[q]) for q in qs)/len(qs)
    ae = 100*sum(allp(v[q]) for q in qs)/len(qs)
    rr = 100*sum(r100(v[q]) for q in qs)/len(qs)
    fixB = sum(1 for q in qs if D[q]['correct'] is False and B[q].startswith('B') and allp(v[q]))
    fixC = sum(1 for q in qs if D[q]['correct'] is False and B[q].startswith('C') and allp(v[q]))
    fixA = sum(1 for q in qs if D[q]['correct'] is False and not B[q].startswith(('A','D')) and allp(v[q]))
    lost = sum(1 for q in qs if D[q]['correct'] is True and allp(base[q]) and not allp(v[q]))
    bc = {c: round(100*sum(frac(v[q]) for q in qs if D[q]['cat']==c)/max(1,sum(1 for q in qs if D[q]['cat']==c)),1) for c in cats}
    print(f"{name:18s} {cr:8.1f} {ae:6.1f} {rr:6.1f} | {fixB:10d} {fixC:12d} {fixA:13d} | {lost:12d} | {bc}")
