"""Research-only typed observation store, bitemporal projection prototype.

Trusted structured sources provide subject, attribute, value, valid time,
recorded time and operation. This is not an automatic text extractor.
"""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from time import perf_counter
import random,json,argparse,statistics,math
from pathlib import Path

@dataclass(frozen=True)
class Event:
    tenant:str
    subject:str
    field:str
    effective:int
    recorded:int
    source:str
    op:str
    value:str

class EventIndex:
    def __init__(self, set_fields=()):
        self.set_fields=set(set_fields)
        self.rows=defaultdict(list)
        self.snapshots={}
    def write(self,event):
        if event.op not in ("assert","retract","add","remove"):
            raise ValueError("unsupported operation")
        key=(event.tenant,event.subject,event.field)
        if any(e.source==event.source for e in self.rows[key]):
            if event in self.rows[key]: return
            raise ValueError("source identifier reused")
        self.rows[key].append(event); self.snapshots.pop(key,None)
    def delete_source(self,tenant,source):
        for key,rows in list(self.rows.items()):
            if key[0]==tenant:
                after=[e for e in rows if e.source!=source]
                if len(after)!=len(rows):
                    self.rows[key]=after;self.snapshots.pop(key,None)
    def _project(self,key,events):
        state={}; uncertain=set(); times=[]; snapshots=[]
        for t,group in groupby(sorted(events,key=lambda e:e.effective),key=lambda e:e.effective):
            group=list(group)
            asserts=[e for e in group if e.op=="assert"]
            if asserts and key[2] not in self.set_fields:
                # Same-time mutually exclusive claims are conflicting, not automatically resolved.
                state={}; uncertain.clear()
            for e in group:
                if e.op in ("assert","add"):
                    state.setdefault(e.value,set()).add(e.source)
            # At equal valid time, retain conflicting assert/retract evidence as unresolved.
            positive={e.value for e in group if e.op in ("assert","add")}
            for e in group:
                if e.op in ("retract","remove") and e.value not in positive:
                    state.pop(e.value,None)
                    uncertain.discard(e.value)
                elif e.op in ("retract","remove"):
                    uncertain.add(e.value)
                    state.setdefault(e.value,set()).add(e.source)
            ambiguous=bool(uncertain)
            # Retain ambiguity conservatively until an unambiguous later overwrite or removal.
            times.append(t)
            snapshots.append((tuple(sorted(state)),ambiguous or (key[2] not in self.set_fields and len(state)>1),
                              tuple(sorted(s for src in state.values() for s in src))))
        return times,snapshots
    def as_of(self,tenant,subject,field,valid,known=None):
        key=(tenant,subject,field)
        if known is None:
            if key not in self.snapshots:self.snapshots[key]=self._project(key,self.rows.get(key,[]))
            times,snapshots=self.snapshots[key]
        else:
            times,snapshots=self._project(key,[e for e in self.rows.get(key,[]) if e.recorded<=known])
        i=bisect_right(times,valid)-1
        return snapshots[i] if i>=0 else ((),False,())

FIELDS=[("general","home"),("medical","medication_record"),("legal","contract_status"),("finance","invoice_status"),("engineering","running_release")]
# Test held-out semantics by field, using explicit typed observations.
def test():
    rows=[]
    for d,f in FIELDS:
        m=EventIndex({"allergies"})
        tenant="t";subject="record"
        def add(source,valid,recorded,op,v,tenant="t",subject="record",field=f):
            m.write(Event(tenant,subject,field,valid,recorded,source,op,v))
        def check(name,valid,expected,ambiguous=False,known=None,tenant="t",subject="record",field=f):
            vals,amb,src=m.as_of(tenant,subject,field,valid,known)
            rows.append(dict(domain=d,case=name,pass_=list(vals)==expected and amb==ambiguous,
                             values=list(vals),ambiguous=amb,source_count=len(src)))
        add("future",30,31,"assert","B")
        add("early",10,40,"assert","A") # late-arriving observation
        check("before first",5,[])
        check("late backfill as-of",15,["A"])
        check("late backfill not yet known",15,[],known=39)
        check("historical after arrival",15,["A"],known=40)
        check("current",50,["B"])
        add("negation",20,45,"retract","A")
        check("late negative closes previous interval",25,[])
        check("negative does not erase replacement",35,["B"])
        check("as known before retraction",25,["A"],known=44)
        add("reaffirm",50,51,"assert","B")
        check("same-value reaffirm",55,["B"])
        add("conflicting",50,52,"assert","C")
        check("same timestamp conflict",55,["B","C"],True)
        add("resolution",60,61,"assert","D")
        check("later explicit overwrite",70,["D"])
        add("other",65,65,"assert","X",tenant="other")
        add("other-record",65,65,"assert","Y",subject="other")
        check("tenant isolation",70,["D"])
        check("separate record",70,["Y"],subject="other")
        check("other tenant",70,["X"],tenant="other")
        m.delete_source("t","resolution")
        check("forget recomputes",70,["B","C"],True)
        check("forget tenant scoped",70,["X"],tenant="other")
        # set-valued facts are additive rather than contradictions
        add("allergy1",10,10,"add","M",field="allergies")
        add("allergy2",20,20,"add","N",field="allergies")
        check("set additive",25,["M","N"],field="allergies")
        add("remove",30,30,"remove","M",field="allergies")
        check("set removal",35,["N"],field="allergies")
        add("remove",30,30,"remove","M",field="allergies") # idempotent duplicate
        check("idempotency",35,["N"],field="allergies")
        add("assert-tie",40,40,"add","Q",field="allergies")
        add("remove-tie",40,41,"remove","Q",field="allergies")
        check("equal-time disagreement",45,["N","Q"],True,field="allergies")
        add("unrelated",50,50,"add","Z",field="allergies")
        check("ambiguity survives unrelated event",55,["N","Q","Z"],True,field="allergies")
        add("resolve-tie",60,60,"remove","Q",field="allergies")
        check("explicit later removal resolves",65,["N","Z"],field="allergies")
    return rows

def scale():
    rng=random.Random(123);m=EventIndex()
    events=[Event(f"t{i%10}",f"s{i//10}","status",t,t,f"{i}-{t}","assert",str(t))
            for i in range(500) for t in range(60)]
    rng.shuffle(events)
    start=perf_counter()
    for e in events:m.write(e)
    write_ms=(perf_counter()-start)*1000
    start=perf_counter()
    for i in range(500):m.as_of(f"t{i%10}",f"s{i//10}","status",59)
    projection_ms=(perf_counter()-start)*1000
    times=[];correct=0
    for _ in range(10000):
        i,t=rng.randrange(500),rng.randrange(60)
        start=perf_counter();v=m.as_of(f"t{i%10}",f"s{i//10}","status",t);times.append((perf_counter()-start)*1000)
        correct+=v[0]==(str(t),)
    return dict(observations=len(events),keys=500,write_ms=write_ms,projection_ms=projection_ms,queries=len(times),
                correct=correct,p50_ms=statistics.median(times),p95_ms=sorted(times)[math.ceil(.95*len(times))-1],
                scope="in-memory, single-thread, pre-materialized valid-time projection; not full NoMem latency")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    rows=test();s=scale()
    Path(a.out).write_text(json.dumps(dict(rows=rows,scale=s),indent=2)+"\n")
    print("typed events",sum(r["pass_"] for r in rows),"/",len(rows),s)
