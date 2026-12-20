import json, sys, time, os
sys.path.insert(0, '/home/user/NoMem/benchmarks')
from qa_bench import _turns, ApproxCounter, CATEGORIES, _questions, _stamp
from nomem import NoMem
from nomem.embed import Model2VecEmbedder
import numpy as np

data = json.load(open('/home/user/NoMem/benchmarks/data/locomo10.json'))
audit = {e['question_id']: e for e in json.load(open('/tmp/audit/errors.json'))}
emb = Model2VecEmbedder(); counter = ApproxCounter()

class Reranker:
    def __init__(self):
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer
        rid = 'cross-encoder/ms-marco-MiniLM-L6-v2'
        self.tok = Tokenizer.from_file(hf_hub_download(rid, 'tokenizer.json'))
        self.tok.enable_truncation(256); self.tok.enable_padding()
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        self.s = ort.InferenceSession(hf_hub_download(rid, 'onnx/model_qint8_avx512_vnni.onnx'), so)
        self.names = [i.name for i in self.s.get_inputs()]
    def score(self, q, docs):
        enc = self.tok.encode_batch([(q, d) for d in docs])
        feed = {'input_ids': np.array([e.ids for e in enc], dtype=np.int64),
                'attention_mask': np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if 'token_type_ids' in self.names:
            feed['token_type_ids'] = np.array([e.type_ids for e in enc], dtype=np.int64)
        return self.s.run(None, feed)[0][:, 0]

def run(name, index_text, rerank_n=0, rr=None, pool=100):
    res = {}; lat = []
    for ci, sample in enumerate(data):
        conv = sample['conversation']
        seq = [(base, i, t) for _, base, i, t in _turns(conv)]
        mem = NoMem(max_tokens=1000, counter=ApproxCounter(), session_id=f"c{ci}", embedder=emb)
        by_dia, orig = {}, {}
        for j, (base, i, t) in enumerate(seq):
            prev = seq[j-1][2] if j > 0 else None
            nxt = seq[j+1][2] if j+1 < len(seq) else None
            m = mem.add("user", index_text(t, prev, nxt), timestamp=base + i * 30)
            by_dia[t['dia_id']] = m.id; orig[m.id] = f"{t['speaker']}: {t['text']}"
        for qi, qa in _questions(sample):
            hits = mem.search(qa['question'], pool)
            order = [h for h in hits]
            if rerank_n:
                top = order[:rerank_n]
                t0 = time.perf_counter()
                sc = rr.score(qa['question'], [orig[h.id] for h in top])
                lat.append(time.perf_counter() - t0)
                rrank = {top[k].id: r for r, k in enumerate(np.argsort(-sc))}
                fused = sorted(top, key=lambda h: -(1/(60+top.index(h)) + 1/(60+rrank[h.id])))
                order = fused + order[rerank_n:]
            used, packed = 0, set()
            for h in order:
                line = f"[{_stamp(h.created_at)}] {orig[h.id]}"
                tk = counter.count(line) + 1
                if used + tk > 1000: continue
                used += tk; packed.add(h.id)
            rank = {h.id: r for r, h in enumerate(order)}
            a = audit.get(f"locomo_{ci}_qa{qi}")
            ev = a['correct_evidence'] if a and a.get('correct_evidence') else qa.get('evidence', [])
            ids = [by_dia[d.strip()] for d in ev if d.strip() in by_dia]
            res[f"{ci}-{qi}"] = {'packed': [i in packed for i in ids], 'rank': [rank.get(i) for i in ids]}
        mem.close()
    if lat: print(name, 'rerank p50 ms', round(1000*np.median(lat),1), 'p95', round(1000*np.percentile(lat,95),1), file=sys.stderr)
    return res

def plain(t, p, n): return f"{t['speaker']}: {t['text']}"
def cap(t, p, n):
    s = plain(t, p, n)
    return s + (f" [shared a photo: {t['blip_caption']}]" if t.get('blip_caption') else "")
def prev1(t, p, n): return plain(t, p, n) + (f" || {p['text']}" if p else "")
def prevnext(t, p, n): return prev1(t, p, n) + (f" || {n['text']}" if n else "")
def prevcap(t, p, n): return cap(t, p, n) + (f" || {p['text']}" if p else "")
def prevnextcap(t, p, n): return cap(t, p, n) + (f" || {p['text']}" if p else "") + (f" || {n['text']}" if n else "")

which = sys.argv[1:]
rr = Reranker() if any('rr' in w for w in which) else None
V = {'base': (plain, 0), 'cap': (cap, 0), 'prev': (prev1, 0), 'prevnext': (prevnext, 0),
     'prevcap': (prevcap, 0), 'prevnextcap': (prevnextcap, 0),
     'base_rr20': (plain, 20), 'base_rr50': (plain, 50), 'base_rr100': (plain, 100),
     'prevcap_rr50': (prevcap, 50), 'prevnextcap_rr50': (prevnextcap, 50)}
for w in which:
    f, n = V[w]
    t0 = time.time()
    out = run(w, f, n, rr)
    json.dump(out, open(f'/tmp/fa/var_{w}.json', 'w'))
    print(w, 'done', round(time.time()-t0), 's', file=sys.stderr)
