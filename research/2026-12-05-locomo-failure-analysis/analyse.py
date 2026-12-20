import json, sys, re
sys.path.insert(0, '/home/user/NoMem/benchmarks')
from qa_bench import _turns, _pack, ApproxCounter, CATEGORIES, _questions
from nomem import NoMem
from nomem.embed import Model2VecEmbedder

data = json.load(open('/home/user/NoMem/benchmarks/data/locomo10.json'))
rows = {}
for l in open('/mnt/project-files/qa-bench/qa_openai_gpt-4o-mini_b1000-potion-weeks2_rows.jsonl'):
    r = json.loads(l)
    if r['system'] == 'nomem-search': rows[r['qid']] = r
audit = {}
for e in json.load(open('/tmp/audit/errors.json')):
    audit[e['question_id']] = e
emb = Model2VecEmbedder()
counter = ApproxCounter()
out = []
match = 0
for ci, sample in enumerate(data):
    conv = sample['conversation']
    mem = NoMem(max_tokens=1000, counter=ApproxCounter(), session_id=f"conv{ci}", embedder=emb)
    by_dia = {}
    for _, base, i, turn in _turns(conv):
        m = mem.add("user", f"{turn['speaker']}: {turn['text']}", timestamp=base + i * 30)
        by_dia[turn['dia_id']] = (m.id, turn)
    for qi, qa in _questions(sample):
        qid = f"{ci}-{qi}"
        hits = mem.search(qa['question'], 100)
        ranks = {h.id: r for r, h in enumerate(hits)}
        # replicate pack, tracking ids
        used, packed, lines = 0, set(), []
        for h in hits:
            from qa_bench import _stamp
            line = f"[{_stamp(h.created_at)}] {h.dated_content}"
            t = counter.count(line) + 1
            if used + t > 1000: continue
            lines.append(line); used += t; packed.add(h.id)
        row = rows.get(qid)
        if row and "\n".join(lines) == row['context']: match += 1
        a = audit.get(f"locomo_{ci}_qa{qi}")
        ev = qa.get('evidence', [])
        if a and a.get('correct_evidence'): ev = a['correct_evidence']
        evs = []
        for d in ev:
            d = d.strip()
            if d not in by_dia: continue
            mid, turn = by_dia[d]
            evs.append({'dia': d, 'rank': ranks.get(mid), 'packed': mid in packed,
                        'caption': turn.get('blip_caption'), 'text': turn['text']})
        out.append({'qid': qid, 'cat': CATEGORIES[qa['category']], 'q': qa['question'], 'gold': str(qa['answer']),
                    'correct': row['correct'] if row else None, 'answer': row['answer'] if row else None,
                    'audit': ({k: a[k] for k in ('error_type', 'correct_answer', 'reasoning')} if a else None),
                    'ev': evs, 'ctx_tokens': used})
    mem.close()
    print('conv', ci, file=sys.stderr)
json.dump(out, open('/tmp/fa/locomo_fa.json', 'w'))
print('rows', len(out), 'context identical to saved run:', match)
