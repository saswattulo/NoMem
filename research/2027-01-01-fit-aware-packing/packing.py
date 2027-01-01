"""Research-only accepted-set-aware archival admission order.

Native _fill handles exact counting, caps, exclusion, stretch, logs, and final
display order. The wrapper changes only the order in which it tries candidates.
No answers, evidence IDs, corpus labels, or extra retrieval calls are used.
"""
from collections import Counter
from contextlib import contextmanager
from math import log
import re
from nomem.annotate import content_terms

_NEG = re.compile(r"\b(?:no|not|never|without|none|neither|nor|cannot|n't)\b", re.I)
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_DATE = re.compile(r"\b(?:today|yesterday|tomorrow|before|after|previously|currently|last|next)\b", re.I)

def signature(m):
    # Do not discount evidence merely because two numerical or polarity states
    # look alike. This is a conservative heuristic, not contradiction detection.
    text=m.content
    return (m.role, m.session_id, tuple(_NUM.findall(text)),
            tuple(x.casefold() for x in _NEG.findall(text)),
            tuple(x.casefold() for x in _DATE.findall(text)))

class Features:
    def __init__(self, candidates, query):
        self.words={m.id:frozenset(content_terms(m.content)) for m in candidates}
        self.sigs={m.id:signature(m) for m in candidates}
        self.q=set(content_terms(query))
        df=Counter(w for ws in self.words.values() for w in ws & self.q)
        self.weights={w:log(1+len(candidates)/(1+df[w])) for w in self.q if df[w]}
        self.overlap={}
    def similarity(self,a,b):
        key=(min(a,b),max(a,b))
        if key not in self.overlap:
            wa,wb=self.words[a],self.words[b]
            if self.sigs[a]!=self.sigs[b] or min(len(wa),len(wb))<8:
                sim=0.
            else:
                sim=len(wa&wb)/max(1,len(wa|wb))
            self.overlap[key]=sim if sim>=.60 else 0.
        return self.overlap[key]

class Admission:
    """A single-pass iterable; reads native accepted messages after each yield."""
    def __init__(self,candidates,included,exclude,features,rank):
        self.candidates=candidates
        self.included=included
        self.exclude=exclude
        self.f=features
        self.rank=rank
    def __len__(self):
        return len(self.candidates)
    def __iter__(self):
        # Native head remains protected; excluded candidates still reach the
        # native skip/log path. Only the next 77 rank positions may be promoted.
        head=[m for m in self.candidates if self.rank[m.id]<3]
        rest=[m for m in self.candidates if 3<=self.rank[m.id]<80]
        tail=[m for m in self.candidates if self.rank[m.id]>=80]
        yield from head
        maxsim={m.id:0. for m in rest}
        seen=set(); covered=set()
        while rest:
            for m in self.included:
                if m.id in seen: continue
                seen.add(m.id); covered |= self.f.words.get(m.id,frozenset()) & self.f.q
                for x in rest:
                    maxsim[x.id]=max(maxsim[x.id],self.f.similarity(m.id,x.id))
            missing=self.f.weights.keys()-covered
            total=sum(self.f.weights[w] for w in missing)
            def utility(m):
                gain=sum(self.f.weights[w] for w in self.f.words[m.id]&missing)/total if total else 0.
                return (1+1.5*gain)/(8+self.rank[m.id])/(1+2*maxsim[m.id])
            # Deterministic tie break by original rank, not provenance ID.
            pick=max(rest,key=lambda m:(utility(m),-self.rank[m.id]))
            rest.remove(pick)
            yield pick
        yield from tail

@contextmanager
def fit_aware(mem):
    """Exclusive experiment-owned instance only; restore methods on exceptions."""
    native=mem._fill
    had="_fill" in vars(mem); previous=vars(mem).get("_fill")
    features={}
    def fill(candidates,cap,flex,exclude,log,shown,why,included,cost_with,rank):
        key=tuple(m.id for m in candidates)
        if key not in features:
            features[key]=Features(candidates,getattr(mem,"_query","") or "")
        ordered=Admission(candidates,included,exclude,features[key],rank)
        return native(ordered,cap,flex,exclude,log,shown,why,included,cost_with,rank)
    try:
        mem._fill=fill
        yield
    finally:
        if had: mem._fill=previous
        else: del mem._fill
