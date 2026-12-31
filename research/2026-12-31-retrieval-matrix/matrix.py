"""Local, LLM-free research matrix. Native NoMem runtime is not modified."""
from collections import defaultdict
from math import exp,log
from pathlib import Path
import random,re,sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks'),str(ROOT/'research/2026-12-31-iterative-retrieval')]
from iterative import BridgeIndex,terms
from nomem import annotate as A, temporal as T
from nomem.retrieval import Hit
from fast_context import memoized_lines

MODES=("baseline","deep_pool400","rules_only","tail_union","anchored_union",
    "chain_order","chain_pack","selective_chain","chain_cost","novelty",
    "random_promote","native_cost","temporal_clock","temporal_pack",
    "temporal_labels","global_decay","gated_decay","fixed2k","adaptive2_4k","oracle")
EXTRA_MODES=("deep_pool100","deep_pool300","deep_pool600","selective_deep","temporal_both","deep_temporal_pack","query_parts","query_cover")
CURRENT=re.compile(r"\b(now|currently|current|still|latest|most recent|recently|today|these days)\b",re.I)
HISTORIC=re.compile(r"\b(previously|formerly|before|after|ago|back then|used to|prior|last year|last month)\b",re.I)
REL=re.compile(r"\b(and|both|between|which|where|why|how|different|relationship|related|same|project|because)\b",re.I)

def distinct(hits,k=200):
    out=[];seen=set();text_seen=set()
    for h in hits:
        mid=h.message.id;key=h.message.content.strip().casefold()
        if mid in seen or key in text_seen:continue
        seen.add(mid);text_seen.add(key);out.append(h)
        if len(out)==k:break
    return out

def unique_order(hits):
    out=[];seen=set()
    for h in hits:
        mid=h.message.id
        if mid not in seen:out.append(h);seen.add(mid)
    return out

class Plan:
    def __init__(self,mem,index,messages,query,now,history_now,gold,qid):
        self.mem=mem;self.index=index;self.messages={m.id:m for m in messages}
        self.query=query;self.now=now;self.history_now=history_now;self.gold=gold;self.qid=qid
        self.native=mem.retriever.search
        self.query_words=terms(query)
        self.cache={};self.exp_cache={};self.ms={};self.calls={}
        self.temporal=bool(T.asks_when(query) or T.find(query,history_now) or CURRENT.search(query) or HISTORIC.search(query))
        self.current=bool(CURRENT.search(query) and not HISTORIC.search(query))
        self.complex=bool(REL.search(query) or self.temporal or len(self.query_words)>=9)
        self.base=self.call(query,200,now)
        self.base_by={h.message.id:h for h in self.base}
        self.base_ms=self.ms[(query,200,now,200,False)]
        self.base_max=self.base[0].score if self.base else 0
        self.margin=(self.base[0].score-self.base[1].score)/max(1e-9,self.base_max) if len(self.base)>1 and self.base_max>0 else 1.

    def call(self,q,k,now,pool=200,rules=False):
        key=(q,k,now,pool,rules)
        if key in self.cache:return self.cache[key]
        r=self.mem.retriever;old_pool=r.config.pool;old_emb=r.embedder
        try:
            r.config.pool=pool
            if rules:r.embedder=None
            t=time.perf_counter()
            hits=self.native(q,k,now,self.mem.session_id)
            self.ms[key]=(time.perf_counter()-t)*1000
            self.cache[key]=hits
        finally:
            r.config.pool=old_pool;r.embedder=old_emb
        return hits

    def bridges(self,anchored=False,third=False):
        key=(anchored,third)
        if key in self.exp_cache:return self.exp_cache[key]
        seen=set();frontier=self.base[:8]; pairs=[]; callkeys=[]
        for depth in range(2,4 if third else 3):
            bs=self.index.select(frontier,self.query_words,seen,True,limit=2)
            following=[];visited=set(h.message.id for h in frontier)
            for term,parent,ids in bs:
                seen.add(term)
                query=f"{term} {self.query}" if anchored else term
                rk=(query,30,self.now,200,False)
                hits=self.call(query,30,self.now);callkeys.append(rk)
                for rank,h in enumerate(hits,1):
                    if h.message.id==parent or h.message.id not in ids:continue
                    # Require the bridge itself, then modestly favor overlap with original query.
                    overlap=len((terms(h.message.content)&self.query_words)-terms(term))
                    utility=(.68**(depth-1))/(8+rank)*(1+.05*min(4,overlap))
                    child=Hit(h.message,h.score,[*h.reasons,f"hop{depth} via #{parent}"])
                    pairs.append((utility,parent,child,term,depth))
                    if child.message.id not in visited:
                        visited.add(child.message.id);following.append((utility,child))
            if not following:break
            frontier=[h for _,h in sorted(following,key=lambda p:(-p[0],p[1].message.id))[:8]]
        pairs.sort(key=lambda p:(-p[0],p[1],p[2].message.id))
        self.exp_cache[key]=(pairs,callkeys)
        return pairs,callkeys

    def union(self,pairs,protect=20,limit=12):
        # Insert a capped novelty allotment after the original query's direct head.
        # Parents already in base remain accessible; preserve native relevance scores.
        novel=[]
        for _,parent,child,_,_ in pairs:
            if child.message.id not in self.base_by and child.message.id not in {h.message.id for h in novel}:
                novel.append(child)
                if len(novel)>=limit:break
        return distinct([*self.base[:protect],*novel,*self.base[protect:]])

    def chain_priority(self,hits,pairs,cost=False):
        hd={h.message.id:h for h in hits}
        head=hits[:8]
        visited={h.message.id for h in head}
        selected=[];used=0
        def pair_cost(p):
            _,parent,child,_,_=p
            return self.mem.counter.count(child.message.content)+(
                self.mem.counter.count(hd[parent].message.content) if parent in hd else 0)+16
        ranked=sorted(pairs,key=lambda p:(-p[0]/max(20,pair_cost(p))**.5,p[1],p[2].message.id)) if cost else pairs
        for _,parent,child,_,_ in ranked:
            if parent not in hd or child.message.id not in hd or child.message.id in visited:continue
            missing=[hd[mid] for mid in [parent,child.message.id] if mid not in visited]
            cost_est=sum(self.mem.counter.count(h.message.content)+8 for h in missing)
            # Soft 650-token priority allotment, not an atomic guarantee.
            if used+cost_est>650:continue
            selected.extend(missing);visited.update(h.message.id for h in missing);used+=cost_est
            if len(selected)>=8:break
        return unique_order([*head,*selected,*hits]),[(p[1],p[2].message.id) for p in ranked if p[1] in hd and p[2].message.id in visited]

    def novelty_order(self,hits):
        head=hits[:5];rest=hits[5:60];picked=[]
        seen=set().union(*(terms(h.message.content) for h in head)) if head else set()
        pos={h.message.id:i for i,h in enumerate(hits)}
        wordsets={h.message.id:terms(h.message.content) for h in rest}
        for _ in range(min(15,len(rest))):
            def utility(h):
                words=wordsets[h.message.id]
                novel=len(words-seen)/max(1,len(words))
                query_overlap=len(words&self.query_words)/max(1,len(self.query_words))
                return (1/(8+pos[h.message.id]))*(1+.65*novel+.35*query_overlap)
            h=max(rest,key=lambda h:(utility(h),-h.message.id));picked.append(h);rest.remove(h)
            seen|=wordsets[h.message.id]
        return unique_order([*head,*picked,*hits])

    def query_cover(self,hits):
        # Prioritize original-query terms not represented in the selected head.
        # No evidence labels, no added retrieval calls.
        useful={w for w in self.query_words if len(w)>2 and w not in A.STOPWORDS}
        head=hits[:5];picked=[];remaining=list(hits[5:80])
        seen=set().union(*(terms(h.message.content) for h in head)) if head else set()
        ws={h.message.id:terms(h.message.content)&useful for h in remaining}
        idf={w:log(1+self.index.n/max(1,len(self.index.postings.get(w,[])))) for w in useful}
        rank={h.message.id:i for i,h in enumerate(hits)}
        for _ in range(min(8,len(remaining))):
            unseen=useful-seen
            if not unseen:break
            def score(h):
                return sum(idf[w] for w in ws[h.message.id]&unseen)/(1+.1*rank[h.message.id])
            h=max(remaining,key=lambda h:(score(h),-rank[h.message.id]))
            if score(h)<=0:break
            remaining.remove(h);picked.append(h);seen|=ws[h.message.id]
        return unique_order([*head,*picked,*hits])

    def original_parts(self):
        ents=A.entities(self.query);phrases=A.keyphrases(self.query,limit=5)
        # If multiple named subjects, separate the original query's subjects;
        # otherwise try two distinct keyphrases with the common named subject.
        ent_words=set().union(*(terms(x) for x in ents)) if ents else set()
        rest=[x for x in self.query.split() if not terms(x)&ent_words]
        if len(ents)>=2:
            queries=[" ".join([e,*rest]) for e in ents[:2]]
        else:
            queries=[" ".join([*ents,p]) for p in phrases if terms(p)-ent_words][:2]
        pairs=[];keys=[]
        for j,q in enumerate(dict.fromkeys(queries)):
            if terms(q)==self.query_words:continue
            keys.append((q,30,self.now,200,False))
            for rank,h in enumerate(self.call(q,30,self.now),1):
                if not terms(q)&terms(h.message.content):continue
                pairs.append((1/(8+rank),-1,h,q,2))
        pairs.sort(key=lambda p:(-p[0],p[2].message.id))
        return pairs,keys

    def time_priority(self,hits):
        if not self.temporal:return hits
        timed=self.mem.store.timed_ids([h.message.id for h in hits])
        ranges=[(r.t_start,r.t_end) for r in T.find(self.query,self.history_now)]
        matched=self.mem.store.in_time_ranges([h.message.id for h in hits],ranges) if ranges else set()
        rank={h.message.id:i for i,h in enumerate(hits)}
        def score(h):
            mid=h.message.id;prior=1/(8+rank[mid])
            return prior*(1.7 if mid in matched else 1.25 if T.asks_when(self.query) and mid in timed else 1)
        return sorted(hits,key=lambda h:(-score(h),rank[h.message.id]))

    def decay(self,hits):
        def score(h):
            age=max(0,(self.history_now-h.message.created_at)/86400)
            return h.score*(.5+.5*exp(-log(2)*age/30))
        return sorted(hits,key=lambda h:(-score(h),h.message.id))

    def get(self,mode):
        hits=self.base;pack=None;keys=[];budget=4000;labels=False;cost=False;links=[]
        if mode.startswith("deep_pool"):
            pool=int(mode.removeprefix("deep_pool"))
            hits=self.call(self.query,200,self.now,pool=pool)
            keys=[(self.query,200,self.now,pool,False)]
        elif mode in ("selective_deep","deep_temporal_pack"):
            if mode=="deep_temporal_pack" or (self.complex and self.margin<=.25):
                hits=self.call(self.query,200,self.now,pool=400)
                keys=[(self.query,200,self.now,400,False)]
                if mode=="deep_temporal_pack":pack=self.time_priority(hits)
        elif mode=="rules_only":
            hits=self.call(self.query,200,self.now,rules=True)
            keys=[(self.query,200,self.now,200,True)]
        elif mode in ("tail_union","anchored_union","chain_order","chain_pack","selective_chain","chain_cost"):
            # Gate on structural complexity plus the observed top-score margin;
            # no category labels, gold answers or benchmark-specific overrides.
            gate=self.complex and self.margin<=.25
            if mode!="selective_chain" or gate:
                pairs,keys=self.bridges(anchored=mode!="tail_union",third=mode=="chain_order")
                hits=self.union(pairs)
                if mode in ("chain_order","chain_pack","selective_chain","chain_cost"):
                    ordered,links=self.chain_priority(hits,pairs,cost=mode=="chain_cost")
                    if mode=="chain_order":hits=ordered
                    else:pack=ordered
        elif mode=="novelty":
            pack=self.novelty_order(hits)
        elif mode=="query_cover":
            pack=self.query_cover(hits)
        elif mode=="query_parts":
            pairs,keys=self.original_parts()
            hits=self.union(pairs)
        elif mode=="random_promote":
            tail=list(hits[8:60]);random.Random(self.qid).shuffle(tail)
            pack=unique_order([*hits[:8],*tail[:8],*hits])
        elif mode=="native_cost":cost=True
        elif mode in ("temporal_clock","temporal_both"):
            if self.temporal:
                hits=self.call(self.query,200,self.history_now)
                keys=[(self.query,200,self.history_now,200,False)]
                if mode=="temporal_both":pack=self.time_priority(hits)
        elif mode=="temporal_pack":pack=self.time_priority(hits)
        elif mode=="temporal_labels":labels=self.temporal
        elif mode=="global_decay" or (mode=="gated_decay" and self.current):
            hits=self.decay(hits)
        elif mode=="fixed2k":budget=2000
        elif mode=="adaptive2_4k":
            if not self.complex and self.margin>.15:budget=2000
        elif mode=="oracle":
            # Gold-aware diagnostic ONLY, never a deployable variant.
            prior=[self.base_by.get(mid,Hit(self.messages[mid],1.0,["oracle"]))
                   for mid in sorted(self.gold) if mid in self.messages]
            hits=distinct([*prior,*hits])
        # Base search is common to all variants; alternatives replace it except expansion.
        keys=list(dict.fromkeys(keys))
        if mode.startswith("deep_pool") or mode=="rules_only" or (mode in ("temporal_clock","temporal_both","selective_deep","deep_temporal_pack") and keys):
            rtime=sum(self.ms[key] for key in keys);calls=len(keys)
        else:
            rtime=self.base_ms+sum(self.ms[key] for key in keys);calls=1+len(keys)
        return hits,pack,budget,labels,cost,links,rtime,calls

    def measure(self,mode,session_of=None,gold_sessions=None):
        hits,pack,budget,labels,cost,links,search_ms,calls=self.get(mode)
        mem=self.mem
        native_search=mem.retriever.search;native_order=mem._packing_order
        old=(mem.max_tokens,mem.update_labels,mem.packing_strategy)
        try:
            mem.retriever.search=lambda query,k,now,session: hits[:k]
            if pack is not None:
                order=[h.message for h in pack]
                mem._packing_order=lambda h,log:order
            mem.max_tokens=budget;mem.update_labels=labels
            mem.packing_strategy="cost" if cost else "rank"
            start=time.perf_counter()
            with memoized_lines(mem):ctx=mem.build_context(query=self.query)
            packing_ms=(time.perf_counter()-start)*1000
        finally:
            mem.retriever.search=native_search;mem._packing_order=native_order
            mem.max_tokens,mem.update_labels,mem.packing_strategy=old
        ids=[h.message.id for h in hits]
        packed={l.ref for l in ctx.log if l.action in ("retrieved","added") and isinstance(l.ref,int)}
        assert len(set(ids))==len(ids)<=200
        assert all(mid in self.messages for mid in ids)
        assert ctx.tokens_used<=budget
        row=dict(mode=mode,gold_n=len(self.gold),r5_n=len(set(ids[:5])&self.gold),
            r20_n=len(set(ids[:20])&self.gold),r200_n=len(set(ids)&self.gold),
            pack_n=len(packed&self.gold),retrieved_packed_n=len(set(ids)&packed&self.gold),
            tokens=ctx.tokens_used,budget=budget,search_ms=round(search_ms,3),
            cached_pack_ms=round(packing_ms,3),calls=calls,
            links_both=sum(a in packed and b in packed for a,b in set(links)),
            links_total=len(set(links)),complex=self.complex,temporal=self.temporal,current=self.current)
        if session_of and gold_sessions:
            sessions=list(dict.fromkeys(session_of[mid] for mid in ids))
            row.update(session_gold_n=len(gold_sessions),session_r5_n=len(set(sessions[:5])&gold_sessions))
        return row
