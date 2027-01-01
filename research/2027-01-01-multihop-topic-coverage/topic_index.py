"""Research-only topic coverage for a frozen, single-session transcript.

Uses only question and source messages; no QA labels, category, or answer.
The caller constructs this index from an already scope-authorized snapshot.
Never share this index across users, sessions, or mutations.
"""
from collections import Counter
import math
import re

import numpy as np
from nomem import annotate as A, textnorm as T
from nomem.retrieval import Hit

MODES = ("baseline", "subject_union", "topic_coverage")

def terms(text):
    return frozenset(w for w in A.content_terms(text) if len(w) >= 2)

def unit(vectors):
    values = np.asarray(vectors, dtype=np.float32)
    return values / np.maximum(1e-12, np.linalg.norm(values, axis=1, keepdims=True))

def unique_hits(hits, limit):
    out, ids, texts = [], set(), set()
    for h in hits:
        mid = h.message.id
        key = T.fold(h.message.content).strip()
        if mid in ids or key in texts:
            continue
        out.append(h)
        ids.add(mid); texts.add(key)
        if len(out) >= limit:
            break
    return out

class TopicIndex:
    def __init__(self, messages, embedder):
        self.messages = tuple(messages)
        self.model = embedder
        self.byid = {m.id: i for i, m in enumerate(messages)}
        if len(self.byid) != len(messages) or len({m.session_id for m in messages}) != 1:
            raise ValueError("index requires a single immutable session with unique IDs")
        self.speakers = tuple(A.speaker_of(m.content) for m in messages)
        self.labels = sorted(set(s for s in self.speakers if s), key=lambda s: (-len(s), s))
        self.body = [m.content.split(":", 1)[1].strip() if s else m.content
                     for m, s in zip(messages, self.speakers)]
        self.words = [terms(b) for b in self.body]
        self.df = Counter(w for ws in self.words for w in ws)
        self.vec = unit(embedder.encode(self.body))
        self.dates = np.asarray([m.created_at for m in messages])
        self.speaker_array = np.asarray(self.speakers, dtype=object)

    def query(self, query, base, k=200):
        if k <= 0 or not base:
            return base, base, dict(active=False, subjects=0, novel=0, promoted=0)
        if any(h.message.id not in self.byid or
               self.messages[self.byid[h.message.id]].content != h.message.content
               for h in base):
            raise ValueError("candidate outside snapshot")
        # Match complete labels, not name substrings; name stripping is only
        # applied to the auxiliary semantic query, never the native query.
        remaining = query
        subjects = []
        for name in self.labels:
            pat = r"(?<!\w)" + re.escape(name) + r"(?:['’]s)?(?!\w)"
            remaining, count = re.subn(pat, " ", remaining, flags=re.I)
            if count:
                subjects.append(name)
        ws = terms(remaining)
        if not subjects or not ws:
            return base, base, dict(active=False, subjects=len(subjects), novel=0, promoted=0)
        qv = unit(self.model.encode([" ".join(sorted(ws))]))[0]
        cos = np.maximum(0, self.vec @ qv)
        weights = {w: math.log1p(len(self.messages) / (1 + self.df[w])) for w in ws}
        denom = sum(weights.values())
        lexical = np.asarray([sum(weights[w] for w in tw & ws) / denom for tw in self.words])
        rank = {h.message.id: i for i,h in enumerate(base)}
        rank_prior = np.asarray([1 / (1 + rank[m.id]/20) if m.id in rank else 0 for m in self.messages])
        relevance = .65*cos + .25*lexical + .10*rank_prior
        pools = []
        for name in subjects:
            selected = np.flatnonzero(self.speaker_array == name)
            if len(selected):
                threshold = max(.10, .40 * float(np.max(cos[selected])))
                selected = [int(i) for i in selected if cos[i] >= threshold or lexical[i] > 0]
                selected.sort(key=lambda i: (-relevance[i], self.messages[i].id))
                pools.append(selected[:80])
        if not any(pools):
            return base, base, dict(active=False, subjects=len(subjects), novel=0, promoted=0)

        def interleave(lists):
            return [lst[j] for j in range(max(map(len, lists), default=0))
                    for lst in lists if j < len(lst)]

        aux = interleave(pools)[:32]
        def hit(i, reason):
            m = self.messages[i]
            if m.id in rank:
                old = base[rank[m.id]]
                return Hit(old.message, old.score, [*old.reasons, reason])
            return Hit(m, float(relevance[i]), [reason])
        # Preserve top 40 original candidates before injecting extra scoped
        # candidates. Same capped set is used for both experimental arms.
        union = unique_hits([*base[:40], *(hit(i,"subject-topic") for i in aux), *base[40:]], k)
        union_ids = {h.message.id for h in union}
        # Diversification only sees candidates which actually survived the union.
        allowed = [[i for i in pool if self.messages[i].id in union_ids] for pool in pools]
        head = union[:5]
        picked = [self.byid[h.message.id] for h in head]
        diverse = []
        for _ in range(16):
            progress = False
            for pool in allowed:
                available = [i for i in pool if i not in picked]
                if not available or len(diverse) >= 16:
                    continue
                top = max(float(relevance[i]) for i in pool)
                def utility(i):
                    same = [j for j in picked if self.speakers[j] == self.speakers[i]]
                    similarity = max((max(0.,float(self.vec[i] @ self.vec[j])) for j in same), default=0.)
                    near = max((max(0.,1-abs(self.dates[i]-self.dates[j])/600.) for j in same), default=0.)
                    return (.75*float(relevance[i])/max(1e-6, top) -
                            .18*similarity - .07*near, -self.messages[i].id)
                i = max(available,key=utility)
                picked.append(i); diverse.append(i); progress = True
            if not progress or len(diverse) >= 16:
                break
        # Interleave topic-coverage evidence with the native rank, not an
        # unrestricted replacement of all high-ranked results.
        promoted = [hit(i,"topic-coverage") for i in diverse]
        ordered = list(head)
        tail = iter(union[5:])
        for p in promoted:
            ordered.append(p)
            ordered.extend([n for n in [next(tail,None)] if n is not None])
        ordered.extend(tail)
        ordered = unique_hits(ordered,k)
        if {h.message.id for h in ordered} != union_ids:
            raise AssertionError("packing-only arm changed candidate membership")
        return union, ordered, dict(active=True, subjects=len(subjects),
                                    novel=len(union_ids-set(rank)), promoted=len(diverse))
