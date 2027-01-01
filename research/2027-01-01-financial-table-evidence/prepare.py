"""Verify PR102 input hashes, create private adjudication tasks, freeze paired representations."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
from layout import Page,baseline,layout

HERE=Path(__file__).resolve().parent
PIN=json.loads((HERE/"pinned_finance.json").read_text())
SEED=20261231

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def dump(p,rows): p.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows))
def write(p,obj):p.write_text(json.dumps(obj,indent=2)+"\n")
def file_hash(p,expected):
    if digest(p)!=expected: raise ValueError(f"hash mismatch: {p.name}")

def verify(root):
    for f,h in PIN["files"].items():file_hash(root/f,h)
    qs=read(root/"open_source.jsonl"); meta=read(root/"document_information.jsonl")
    companies=sorted({q["company"] for q in qs})
    if len(qs)!=150 or len(companies)!=32:raise ValueError("cohort mismatch")
    random.Random(SEED).shuffle(companies)
    docids={d:i for i,d in enumerate(sorted({x["doc_name"] for x in meta}))}
    result={}
    for split,cs in [("dev",companies[:3]),("test",companies[8:16])]:
        docs=defaultdict(list)
        for i,q in enumerate(qs):
            if q["company"] in cs:docs[q["doc_name"]].append((i,q))
        pin=PIN[split]
        if len(docs)!=pin["documents"] or sum(map(len,docs.values()))!=pin["counts"]["selected"]:
            raise ValueError("pinned selection mismatch")
        checks={}
        for doc in docs:
            if Path(doc).name!=doc:raise ValueError("invalid document path")
            pdfhash=digest(root/(doc+".pdf")); texthash=digest(root/(doc+".txt"))
            checks[pdfhash]=texthash
        if checks!=pin["pdf_to_text"]:raise ValueError("PDF/text hash mismatch")
        file_hash(root/f"finance-{split}.jsonl",pin["sha256"])
        result[split]=[(d,docids[d],str(companies.index(items[0][1]["company"])),items)
                       for d,items in sorted(docs.items())]
    return result

def loadpages(root,doc):
    p=(root/(doc+".txt")).read_text().split(chr(12))
    if p and not p[-1]:p.pop()
    return [Page(t,i) for i,t in enumerate(p)]

def page_match(page,e):
    terms=lambda s:set(re.findall(r"[a-z0-9]+",s.lower()))
    ref=terms(e["evidence_text_full_page"])
    return bool(ref and len(ref&terms(page.text))/len(ref)>=.9)

def inspect_inputs(root,groups):
    """Returns complete source docs, baseline exact labels and private missing-evidence tasks."""
    docs=[]; tasks=[]; counts=Counter()
    for split,items in groups.items():
        old={str(x["corpus_id"]):x for x in read(root/f"finance-{split}.jsonl")}
        for doc,docid,group,qs in items:
            pages=loadpages(root,doc)
            base=[b for p in pages for b in baseline(p)]
            alt=[b for p in pages for b in layout(p)]
            counts[f"{split}_pages"]+=len(pages)
            counts[f"{split}_source_words"]+=sum(len(p.words) for p in pages)
            counts[f"{split}_baseline_blocks"]+=len(base)
            counts[f"{split}_layout_blocks"]+=len(alt)
            counts[f"{split}_table_blocks"]+=sum(b["kind"]=="table" for b in alt)
            counts[f"{split}_layout_repeated_words"]+=sum(z-a for b in alt for _,a,z in b["ranges"])-sum(len(p.words) for p in pages)
            orig=old.get(str(docid))
            if orig and [(m["id"],m["text"]) for m in orig["messages"]]!=[(m["id"],m["text"]) for m in base]:
                raise ValueError("canonical baseline does not match PR102")
            oq={str(x["id"]):x for x in orig["queries"]} if orig else {}
            queries=[]
            for i,q in qs:
                qid=str(i); refs=[]
                for ei,e in enumerate(q["evidence"]):
                    n=e["evidence_page_num"]
                    valid=e["doc_name"]==doc and isinstance(n,int) and 0<=n<len(pages) and bool(pages[n].words)
                    r=pages[n].exact(e["evidence_text"]) if valid else None
                    coarse=bool(valid and (r or page_match(pages[n],e)))
                    item=dict(evidence_index=ei,page=n,valid=valid,coarse=coarse,ranges=[r] if r else None)
                    refs.append(item)
                    if not r:
                        tasks.append(dict(qid=qid,evidence_index=ei,split=split,corpus_id=str(docid),
                             document=doc,annotated_document=e["doc_name"],page=n,valid_page=valid,
                             baseline_page_verified=coarse,evidence_text=e["evidence_text"]))
                        counts[f"{split}_review_items"]+=1
                exact=bool(refs and all(x["ranges"] for x in refs))
                was_exact=bool(oq.get(qid,{}).get("gold"))
                if exact!=was_exact:
                    raise ValueError(f"automatic alignment differs from PR102 (qid={qid}); investigate before evaluation")
                if exact:
                    # Confirm source word anchors touch precisely the original baseline block IDs.
                    anchor_words={(p,k) for x in refs for p,a,b in x["ranges"] for k in range(a,b)}
                    touched={m["id"] for m in base if any((p,k) in anchor_words for p,a,b in m["ranges"] for k in range(a,b))}
                    if touched!=set(oq[qid]["gold"]):raise ValueError("original block mapping mismatch")
                counts[f"{split}_questions"]+=1
                counts[f"{split}_auto_exact"]+=int(exact)
                queries.append(dict(qid=qid,text=q["question"],auto_exact=exact,refs=refs,
                                    label=oq.get(qid,{}).get("label","unknown")))
            docs.append(dict(split=split,corpus_id=str(docid),group=group,pages=pages,
                             baseline=base,layout=alt,queries=queries))
    return docs,tasks,counts

def apply_reviews(docs,tasks,reviews):
    expected={(r["qid"],r["evidence_index"]) for r in tasks}
    review={}
    for r in reviews:
        key=(str(r["qid"]),r["evidence_index"])
        if key not in expected or key in review:raise ValueError("unknown/duplicate review")
        if r.get("status") not in ("verified","unresolved") or not str(r.get("note","")).strip():
            raise ValueError("review status and rationale required")
        if r["status"]=="unresolved" and r.get("ranges"):
            raise ValueError("unresolved review cannot supply ranges")
        review[key]=r
    if set(review)!=expected:raise ValueError("every missing item must be reviewed, including unresolved")
    out=[];counts=Counter()
    for doc in docs:
        queries=[]
        for q in doc["queries"]:
            refs=q["refs"]
            for ref in refs:
                if ref["ranges"]:continue
                r=review[q["qid"],ref["evidence_index"]]
                counts[f"{doc['split']}_{r['status']}_items"]+=1
                if r["status"]=="unresolved":continue
                if not ref["valid"]:raise ValueError("cannot verify unsupported/missing source page")
                ranges=r.get("ranges",[])
                if not ranges:raise ValueError("verified review needs word ranges")
                previous=-1
                for p,a,b in ranges:
                    if p!=ref["page"] or type(a)!=int or type(b)!=int or not previous<=a<b<=len(doc["pages"][p].words):
                        raise ValueError("invalid word interval")
                    if a<0:raise ValueError("negative range")
                    previous=b
                ref["ranges"]=ranges
                ref["coarse"]=True
            items=[r["ranges"] for r in refs] if refs and all(r["ranges"] for r in refs) else []
            pages=sorted({r["page"] for r in refs}) if refs and all(r["coarse"] for r in refs) else []
            queries.append(dict(qid=q["qid"],text=q["text"],auto_exact=q["auto_exact"],
                                items=items,pages=pages,label=q["label"]))
            counts[f"{doc['split']}_all_questions"]+=1
            counts[f"{doc['split']}_gold_questions"]+=bool(items)
            counts[f"{doc['split']}_coarse_questions"]+=bool(pages)
        out.append({k:doc[k] for k in ("split","corpus_id","group","baseline","layout")}|{"queries":queries})
    return out,counts

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--reviews",type=Path)
    a=ap.parse_args()
    os.umask(0o077)
    root=a.root.resolve();out=a.out.resolve()
    if out==root or root in out.parents or HERE.parents[1] in out.parents:ap.error("use new private output directory outside input and repository")
    groups=verify(root);docs,tasks,counts=inspect_inputs(root,groups)
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"review_tasks.jsonl",tasks)
    manifest={"counts":dict(counts),"input_revision":PIN["revision"],"seed":SEED,
              "layout_sha256":digest(HERE/"layout.py"),"prepare_sha256":digest(HERE/"prepare.py"),
              "tasks_sha256":digest(out/"review_tasks.jsonl")}
    if a.reviews:
        rows,stats=apply_reviews(docs,tasks,read(a.reviews))
        for split in ("dev","test"):
            dest=out/f"{split}.jsonl";dump(dest,[d for d in rows if d["split"]==split])
            manifest[f"{split}_sha256"]=digest(dest)
        manifest.update(reviews_sha256=digest(a.reviews),adjudication=dict(stats))
    else:manifest["status"]="awaiting_private_adjudication"
    write(out/"manifest.json",manifest)
    print(json.dumps(manifest,indent=2))
if __name__=="__main__":main()
