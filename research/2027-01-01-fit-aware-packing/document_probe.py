"""Constructed document probes, not real legal/financial/medical benchmarks."""
import argparse,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from nomem import NoMem,ScriptCounter,ConflictConfig,Model2VecEmbedder
from run import evaluate,summarize

CASES=(
 ("finance","operating cash flow","capital expenditure","2024 consolidated reporting",
  "Operating cash flow was 420 million dollars.","Capital expenditure totaled 120 million dollars."),
 ("legal","renewal notice","termination exception","Northwind services agreement",
  "Renewal notice must be received ninety days before expiry.","Termination exception applies to an unremedied material breach."),
 ("operations","inspection interval","replacement trigger","Northwind pump maintenance",
  "Inspection interval is every six weeks.","Replacement trigger is a verified seal leak."),
)
TOPICS=["overview","governance","records","controls","reviews","administration",
        "staffing","reporting","scope","training","authorization","documentation",
        "approvals","reconciliation","monitoring","implementation","audit",
        "exceptions","schedule","communications"]
def build(case,variant):
    domain,a,b,subject,ev1,ev2=case
    # Gold source spans are complete source messages, not injected into query.
    rng=random.Random(20270101+variant)
    evidence=[f"{subject}. Source register {ev1}",f"{subject}. Source schedule {ev2}"]
    sources=[]
    for i in range(60):
        topic=TOPICS[i%len(TOPICS)]
        common=a if i%5!=0 else b
        if variant%3==0: common=a if i%12!=0 else b
        # Related-looking but non-answer discussion. Different lengths and
        # distinct table/reference labels preserve provenance of each span.
        base=f"{subject}: {topic}. The {common} review refers to the source register. "
        filler=[
           f"The {topic} team maintains a record of approvals and keeps working papers available for verification.",
           "Sources should distinguish draft entries from approved records and document any incomplete review steps.",
           "The reporting package contains background commentary, reconciliation notes and the applicable review procedure.",
           "Prior reports may use different labels, and a comparison must preserve the intended scope of each record.",
           "Reviewers should refer to supporting schedules rather than infer a value from the overview narrative.",
           "Working notes are not authoritative evidence of the final decision or reported quantity.",
           f"Document section {i+1} records the responsibility of the assigned reviewer and retains an audit trail.",
        ]
        length=2 if variant%3==1 else 7 if variant%3==2 else (3+i%5)
        text=base+" ".join(filler[:length])
        sources.append((text,False))
    # Independent source positions vary across six controlled replicas.
    for text in evidence:
        sources.insert(rng.randrange(len(sources)+1),(text,True))
    query=f"According to {subject}, what are the {a} and {b}?"
    return domain,query,sources

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    model=Model2VecEmbedder(a.model)
    rows=[]
    for index,case in enumerate(CASES):
        for var in range(6):
            domain,q,source=build(case,var)
            # Guard, archival-only document config matches PR #102 except
            # ScriptCounter instead of exact tokenizer and constructed sources.
            opts=dict(counter=ScriptCounter(),embedder=model,facts_ratio=0,annotate=False,
                      conflicts=ConflictConfig(enabled=False),guard_memories=True,strict_budget=True,resolve_dates=False)
            archive=NoMem.deep_retrieval(user_id="target",session_id="archive",**opts)
            try:
                other=NoMem.deep_retrieval(db=archive.store,user_id="foreign",session_id="archive",**opts)
                reader=NoMem.deep_retrieval(db=archive.store,user_id="target",session_id="active",scope="user",**opts)
                gold=set();allowed=set()
                for j,(t,g) in enumerate(source):
                    m=archive.add_user(t,timestamp=1700000000+j)
                    allowed.add(m.id)
                    if g:gold.add(m.id)
                foreign=other.add_user(source[0][0],timestamp=1700000000)
                assert not reader.search_hits(q,200,scope="session")
                assert not reader.build_context(q,scope="session").messages
                rr=evaluate(reader,q,gold,allowed,f"{domain}-{var}",domain,index*6+var,scope="user",foreign=foreign.id)
                rows+=rr
                print(f"{domain}-{var}: {[(r['arm'],r['pack_n'],r['candidate_n']) for r in rr]}",flush=True)
            finally:
                archive.close()
                if hasattr(model,"_mats"):model._mats.clear()
    (a.out/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    ss=summarize(rows)
    # replicas reuse templates; bootstrap by question is not independent,
    # remove apparent intervals rather than claim statistical inference.
    for obj in [ss["overall"],*ss["categories"].values()]:obj.pop("ci95")
    ss.update(constructed=True,templates=3,replicas=6,builds=len(rows),api_cost_usd=0,
              counter="ScriptCounter",scope_violations=0,budget_violations=0)
    (a.out/"summary.json").write_text(json.dumps(ss,indent=2)+"\n")
    print(json.dumps(ss,indent=2))
if __name__=="__main__":main()
