"""Profile-guided graph retrieval using explicit record IDs and relation vocabulary.

All data synthetic; compare text-only native retrieval to bounded ID graph.
No gold used during candidate discovery. The profile must be supplied by an
integrator; arbitrary free-text name/coreference resolution is not tested.
"""
import argparse,json,math,random,re,time,statistics,sys
from collections import defaultdict,deque
from pathlib import Path
from nomem import NoMem,ScriptCounter,RetrievalConfig,Hit,Model2VecEmbedder
from profiles import Concepts,identifiers,IDENT
from fixtures import DOMAINS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"2026-12-31-retrieval-matrix"))
from fast_context import memoized_lines

REL={
 "medical":["assigned to","references encounter","links record"],
 "legal":["governs","incorporates","references exhibit"],
 "finance":["linked to account","settled through","references ledger"],
 "engineering":["owns service","uses component","deployed through"],
 "general":["works on","participates in","associated with"],
}

class Graph:
    def __init__(self, messages, concepts, predicates):
        self.messages={m.id:m for m in messages};self.concepts=concepts
        self.edges=defaultdict(list);self.facts=defaultdict(list)
        for m in messages:
            parts=[s.upper() for s in IDENT.findall(m.content)]
            if len(parts)==2 and any(f" {p} " in m.content.casefold() for p in predicates):
                self.edges[parts[0]].append((parts[1],m.id))
            if len(parts)==1:
                for tag in concepts.tags(m.content):
                    self.facts[(parts[0],tag)].append(m.id)
    def search(self,q,depth=3,branches=4,visits=24):
        entities,tags=identifiers(q),self.concepts.tags(q)
        if len(entities)!=1 or len(tags)!=1:return [],0
        origin,tag=next(iter(entities)),next(iter(tags))
        queue=deque([(origin,())]);seen={origin}; chosen=[];count=0
        while queue and count<visits:
            label,path=queue.popleft();count+=1
            for mid in self.facts.get((label,tag),[]):
                chosen.extend((*path,mid))
            if len(path)==depth:continue
            for nxt,mid in sorted(self.edges.get(label,[]))[:branches]:
                if nxt in seen:continue
                seen.add(nxt);queue.append((nxt,(*path,mid)))
        ids=list(dict.fromkeys(chosen))
        return [Hit(self.messages[i],1.0,["bounded-profile-path"]) for i in ids],count

def run_domain(domain,model):
    schema=DOMAINS[domain][1];concept=next(iter(schema))
    field,alias,_,_=schema[concept];otherfield=list(schema.values())[1][0]
    profile=Concepts({c:t[3] for c,t in schema.items()})
    records=[];queries=[]
    for i in range(18):
        depth=i%3+1
        nodes=[f"R{i*4+j:03d}" for j in range(depth+1)]
        gold=[]
        for j in range(depth):
            line=f"{nodes[j]} {REL[domain][j]} {nodes[j+1]}."
            key=f"{i}-edge{j}";gold.append(key); records.append((key,line))
        key=f"{i}-answer";gold.append(key);records.append((key,f"{nodes[-1]} | {field}: Value-{i:03d}."))
        records.append((f"{i}-ref",f"{nodes[0]} | {otherfield}: Unrelated-{i:03d}."))
        records.append((f"{i}-sink",f"{nodes[-1]} | {otherfield}: Distractor-{i:03d}."))
        # Harmless cycle cannot add new graph nodes.
        records.append((f"{i}-cycle",f"{nodes[-1]} {REL[domain][0]} {nodes[0]}."))
        queries.append((f"{nodes[0]} | {alias}?",gold,depth))
    random.Random(20261231).shuffle(records)
    mem=NoMem.deep_retrieval(retrieval_top_k=20, counter=ScriptCounter(),user_id="target",session_id="archive",embedder=model,
          retrieval=RetrievalConfig(pool=200),facts_ratio=0)
    mids={};messages=[]
    for i,(key,line) in enumerate(records):
        m=mem.add("user",line,timestamp=1704067200+60*i);mids[key]=m.id;messages.append(m)
    reader=NoMem.deep_retrieval(retrieval_top_k=20,max_tokens=1000,counter=ScriptCounter(),user_id="target",session_id="active",
         db=mem.store,scope="user",embedder=model,retrieval=RetrievalConfig(pool=200),facts_ratio=0)
    graph=Graph(messages,profile,REL[domain]);native=reader.search_hits;rows=[]
    for ix,(query,gold,depth) in enumerate(queries):
        expected={mids[g] for g in gold}
        for arm in ("baseline","graph1","graph2","graph3"):
            def rank(q,k=None,*,scope=None):
                k=5 if k is None else k
                if arm=="baseline" or scope=="session":return native(q,k,scope=scope)
                found,_=graph.search(q,int(arm[-1]))
                base=native(q,k,scope=scope)
                seen={h.message.id for h in found}
                return (found+[h for h in base if h.message.id not in seen])[:k]
            reader.search_hits=rank
            t=time.perf_counter();hits=rank(query,20);search_ms=(time.perf_counter()-t)*1000
            found={h.message.id for h in hits}
            for budget in (1000,4000):
                reader.max_tokens=budget
                t=time.perf_counter()
                with memoized_lines(reader):ctx=reader.build_context(query)
                context_ms=(time.perf_counter()-t)*1000
                shown={e.ref for e in ctx.log if e.action=="retrieved" and isinstance(e.ref,int)}
                rows.append(dict(domain=domain,depth=depth,case=ix,arm=arm,budget=budget,
                    candidate_recall=len(found&expected)/len(expected),context_recall=len(shown&expected)/len(expected),
                    full=expected<=shown,tokens=ctx.tokens_used,search_ms=search_ms,context_ms=context_ms,
                    budget_ok=ctx.tokens_used<=budget))
    # No fallback graph results on ambiguous or missing concept, or no known subject.
    controls=[("ambiguous subjects",f"R000 R004 {alias}?"),("absent concept","R000 unknown category?"),("missing subject",f"{alias}?"),("unknown subject",f"R999 {alias}?")]
    controls=[dict(domain=domain,case=name,pass_=not graph.search(q)[0]) for name,q in controls]
    mem.close()
    return rows,controls

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    model=Model2VecEmbedder(a.model);rows=[];controls=[]
    for d in DOMAINS:
        r,c=run_domain(d,model);rows+=r;controls+=c;print(d,len(r),flush=True)
    summary=[]
    for arm in ("baseline","graph1","graph2","graph3"):
        for budget in (1000,4000):
            for depth in (1,2,3,"all"):
                rr=[r for r in rows if r["arm"]==arm and r["budget"]==budget and (depth=="all" or r["depth"]==depth)]
                summary.append(dict(arm=arm,budget=budget,depth=depth,n=len(rr),
                  candidate_recall=statistics.mean(r["candidate_recall"] for r in rr),
                  context_recall=statistics.mean(r["context_recall"] for r in rr),full=statistics.mean(r["full"] for r in rr),
                  tokens=statistics.mean(r["tokens"] for r in rr),
                  search_p95_ms=sorted(r["search_ms"] for r in rr)[math.ceil(.95*len(rr))-1],
                  context_p95_ms=sorted(r["context_ms"] for r in rr)[math.ceil(.95*len(rr))-1]))
    Path(a.out).write_text(json.dumps(dict(rows=rows,controls=controls,summary=summary),indent=2)+"\n")
    print("rows",len(rows),"controls",sum(c["pass_"] for c in controls),"/",len(controls))
if __name__=="__main__":main()
