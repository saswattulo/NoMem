"""Paired category-1 LoCoMo reader/judge run, using the existing benchmark prompts."""
import argparse
import hashlib
import json
import math
import importlib.metadata
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks"),
                str(ROOT / "research" / "2026-12-31-iterative-retrieval")]
import qa_bench as qa
from iterative import BridgeIndex, IterativeSearch
from nomem import ApproxCounter, Model2VecEmbedder, NoMem, RetrievalConfig
from locomo_text import turn_caption

BUDGET = 4000
K = 200
MODES = ("baseline", "hybrid3")
MODEL = "gpt-4o-mini"
OUTPUT_CAP = 256


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def append(path, row):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def build_conversation(ci, sample, embedder, audit=None, modes=MODES):
    mem = NoMem(max_tokens=BUDGET, counter=ApproxCounter(), guard_memories=False,
                session_id=f"conv{ci}", retrieval_top_k=K,
                retrieval=RetrievalConfig(pool=K), archival_ratio="auto", embedder=embedder)
    messages, by_dia, rows = [], {}, []
    try:
        for _, base, i, turn in qa._turns(sample["conversation"]):
            m = mem.add("user", f"{turn['speaker']}: {turn['text']}",
                        timestamp=base+i*30, caption=turn_caption(turn))
            messages.append(m)
            by_dia[turn["dia_id"]] = m.id
        wrapper = IterativeSearch(mem.retriever.search, BridgeIndex(messages))
        mem.retriever.search = wrapper
        for qi, question in qa._questions(sample):
            if question["category"] != 1:
                continue
            # Canonical judge cohort remains unfiltered, including audit flags.
            flag = (audit or {}).get(f"locomo_{ci}_qa{qi}", {})
            evidence = flag.get("correct_evidence") or question.get("evidence") or []
            gold = {by_dia[s.strip()] for s in evidence if s.strip() in by_dia}
            supported = flag.get("error_type") != "WRONG_GOLD" and bool(gold)
            order = modes[qi % len(modes):] + modes[:qi % len(modes)]
            for mode in order:
                wrapper.mode = mode
                t = time.perf_counter()
                ctx = mem.build_context(query=question["question"])
                build_ms = (time.perf_counter()-t)*1000
                calls = wrapper.calls
                packed = {e.ref for e in ctx.log
                          if e.action in {"retrieved","added"} and isinstance(e.ref,int)}
                hits = mem.search_hits(question["question"], K)
                ids = {h.message.id for h in hits}
                if ctx.tokens_used > BUDGET or len(hits)>K or not (ids | packed)<=set(by_dia.values()):
                    raise AssertionError("budget, candidate or scope invariant")
                rows.append({"system":mode, "conv":ci, "qid":f"{ci}-{qi}",
                    "category":"multi-hop", "budget":BUDGET, "question":question["question"],
                    "gold":str(question["answer"]), "context":ctx.text,
                    "context_tokens":ctx.tokens_used, "retrieval_ms":build_ms,
                    "context_sha256":digest(ctx.text), "search_calls":calls,
                    "gold_n":len(gold) if supported else None,
                    "retrieved_n":len(gold & ids) if supported else None,
                    "packed_n":len(gold & packed) if supported else None,
                    "audit_flag":flag.get("error_type"),
                    "evidence_source":"audited" if audit else "dataset"})
        return rows
    finally:
        # Reused experiment-owned model; discard old store-scoped matrices.
        if embedder is not None and hasattr(embedder, "_mats"):
            embedder._mats.clear()
        mem.close()


def check_pairs(rows):
    pairs = defaultdict(dict)
    for r in rows:
        if r["category"] != "multi-hop" or r["system"] not in MODES:
            raise ValueError("unexpected category or arm")
        if r["system"] in pairs[r["qid"]]:
            raise ValueError("duplicate arm/qid")
        pairs[r["qid"]][r["system"]] = r
    if not pairs:
        raise ValueError("no questions")
    for qid, pair in pairs.items():
        if set(pair) != set(MODES):
            raise ValueError(f"incomplete pair {qid}")
        a,b = [pair[m] for m in MODES]
        if (a["question"],a["gold"],a["conv"]) != (b["question"],b["gold"],b["conv"]):
            raise ValueError(f"nonidentical question/gold {qid}")
    return pairs


def prepare(args):
    if not args.model_dir.is_dir():
        raise ValueError("provide pinned local Potion directory")
    raw = args.data.read_bytes()
    data = json.loads(raw)
    audit = {r["question_id"]:r for r in json.loads(args.audit.read_text())} if args.audit else {}
    args.out.mkdir(parents=True, exist_ok=False)
    embedder = Model2VecEmbedder(str(args.model_dir))
    rows = []
    for ci,sample in enumerate(data):
        batch=build_conversation(ci,sample,embedder,audit)
        rows.extend(batch)
        for row in batch:
            append(args.out/"contexts.private.jsonl",row)
        print(f"conversation {ci+1}/{len(data)} complete",flush=True)
    pairs = check_pairs(rows)
    expected=sum(q["category"]==1 for s in data for _,q in qa._questions(s))
    if len(pairs)!=expected:
        raise AssertionError("canonical cohort incomplete")
    model_files={str(f.relative_to(args.model_dir)):hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in sorted(args.model_dir.rglob("*")) if f.is_file()}
    manifest={"model_files":model_files,"model2vec_version":importlib.metadata.version("model2vec"),
        "data_sha256":hashlib.sha256(raw).hexdigest(),
        "audit_sha256":hashlib.sha256(args.audit.read_bytes()).hexdigest() if args.audit else None,
        "cohort":len(pairs),"arms":list(MODES),"budget":BUDGET,"pool":K,
        "guard_memories":False,"counter":ApproxCounter().signature(),
        "answer_prompt_sha256":digest(qa.ANSWER_PROMPT),"judge_prompt_sha256":digest(qa.JUDGE_PROMPT),
        "contexts_sha256":hashlib.sha256((args.out/"contexts.private.jsonl").read_bytes()).hexdigest()}
    (args.out/"contexts-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))


class BudgetModel:
    """Sequential, no automatic retries. Journal attempts and actual provider usage."""
    def __init__(self, journal, cap, price_in, price_out):
        import tiktoken
        from openai import OpenAI
        self.client = OpenAI(max_retries=0, timeout=120)
        self.enc = tiktoken.encoding_for_model(MODEL)
        self.journal = journal
        self.cap, self.price_in, self.price_out = cap, price_in, price_out
        records = read_rows(journal) if journal.exists() else []
        cfg={"status":"config","model":MODEL,"max_completion_tokens":OUTPUT_CAP,
             "input_usd_per_million":price_in,"output_usd_per_million":price_out}
        if records and records[0]!=cfg:
            raise ValueError("journal model/price configuration changed")
        if not records:
            append(journal,cfg)
        self.cache = {r["key"]:r for r in records if r["status"]=="success"}
        started = {r["key"] for r in records if r["status"]=="started"}
        if started - self.cache.keys():
            raise RuntimeError("unresolved prior request; reconcile provider usage before resuming")
        if any(r["finish_reason"]!="stop" for r in self.cache.values()):
            raise RuntimeError("journal contains a non-stop response; inspect before resuming")
        self.spent=sum(r["cost_usd"] for r in self.cache.values())

    def estimate(self,prompt):
        # Conservative estimate, not a provider-guaranteed input-token upper bound.
        n=math.ceil(1.1*len(self.enc.encode(prompt))+128)
        return (n*self.price_in+OUTPUT_CAP*self.price_out)/1e6

    def __call__(self,prompt,role="user",json_mode=False):
        key=digest([MODEL,role,json_mode,prompt])
        if key in self.cache:
            return self.cache[key]["text"]
        reserve=self.estimate(prompt)
        if self.spent+reserve>self.cap:
            raise RuntimeError("approved cost cap would be exceeded by next request")
        append(self.journal,{"status":"started","key":key,"reserved_usd":reserve})
        t=time.perf_counter()
        kw={"response_format":{"type":"json_object"}} if json_mode else {}
        r=self.client.chat.completions.create(model=MODEL, temperature=0.0,
            messages=[{"role":role,"content":prompt}],max_completion_tokens=OUTPUT_CAP,**kw)
        u=r.usage
        cost=(u.prompt_tokens*self.price_in+u.completion_tokens*self.price_out)/1e6
        row={"status":"success","key":key,"text":r.choices[0].message.content or "",
             "finish_reason":r.choices[0].finish_reason,"response_model":r.model,
             "request_id":r.id,"input_tokens":u.prompt_tokens,"output_tokens":u.completion_tokens,
             "cost_usd":cost,"latency_ms":1000*(time.perf_counter()-t)}
        append(self.journal,row)
        self.cache[key]=row
        self.spent+=cost
        if self.spent>self.cap or row["finish_reason"]!="stop":
            raise RuntimeError("cap exceeded or truncated response; stop and report")
        return row["text"]


def score_one(row, model):
    answer=model(*qa._answer_req(row))
    verdict=model(*qa._judge_req(row,answer))
    try:
        label=str(json.loads(verdict)["label"]).upper()
    except (json.JSONDecodeError,KeyError,TypeError):
        raise ValueError("judge did not return canonical JSON label")
    if label not in {"CORRECT","WRONG"}:
        raise ValueError("invalid judge label")
    # No questions, gold answer strings, contexts, generated answers, verdict text.
    metric={k:row[k] for k in ("system","conv","qid","category","context_tokens",
             "retrieval_ms","context_sha256","search_calls","gold_n","retrieved_n","packed_n","audit_flag","evidence_source")}
    return metric | {"correct":qa.parse_label(verdict),"f1":qa.token_f1(answer,row["gold"])}


def summarize(rows):
    by=defaultdict(dict)
    for r in rows:
        if r["system"] in by[r["qid"]]:
            raise ValueError("duplicate score")
        by[r["qid"]][r["system"]]=r
    if not by or any(set(p)!=set(MODES) for p in by.values()):
        raise ValueError("incomplete paired scores")
    result={}
    for mode in MODES:
        rr=[p[mode] for p in by.values()]
        supported=[r for r in rr if r["gold_n"]]
        result[mode]={"questions":len(rr),"J":100*statistics.mean(r["correct"] for r in rr),
            "F1":100*statistics.mean(r["f1"] for r in rr),
            "mean_counted_tokens":statistics.mean(r["context_tokens"] for r in rr),
            "mean_search_calls":statistics.mean(r["search_calls"] for r in rr),
            "context_p50_ms":statistics.median(r["retrieval_ms"] for r in rr),
            "context_p95_ms":sorted(r["retrieval_ms"] for r in rr)[math.ceil(.95*len(rr))-1],
            "evidence_questions":len(supported),
            "R200":100*statistics.mean(r["retrieved_n"]/r["gold_n"] for r in supported) if supported else None,
            "context_recall":100*statistics.mean(r["packed_n"]/r["gold_n"] for r in supported) if supported else None,
            "all_evidence":100*statistics.mean(r["packed_n"]==r["gold_n"] for r in supported) if supported else None,
            "candidate_gap":sum(r["packed_n"]<r["gold_n"] and r["retrieved_n"]<r["gold_n"] for r in supported),
            "packing_gap":sum(r["packed_n"]<r["gold_n"] and r["retrieved_n"]==r["gold_n"] for r in supported),
            "wrong_with_all_evidence":sum(not r["correct"] and r["packed_n"]==r["gold_n"] for r in supported)}
    deltas=defaultdict(list)
    for p in by.values():
        a,b=[p[m] for m in MODES]
        deltas[a["conv"]].append(int(b["correct"])-int(a["correct"]))
    clusters=list(deltas.values())
    rng=random.Random(20261231)
    boot=[]
    for _ in range(5000):
        picked=rng.choices(clusters,k=len(clusters))
        boot.append(100*sum(map(sum,picked))/sum(map(len,picked)))
    boot.sort()
    result["paired"]={"J_delta_pp":result["hybrid3"]["J"]-result["baseline"]["J"],
        "J_95ci_pp":[boot[125],boot[4874]] if len(clusters)>1 else None,
        "conversations":len(clusters),
        "wrong_to_right":sum(not p["baseline"]["correct"] and p["hybrid3"]["correct"] for p in by.values()),
        "right_to_wrong":sum(p["baseline"]["correct"] and not p["hybrid3"]["correct"] for p in by.values())}
    return result


def score(args):
    args.out.mkdir(parents=True,exist_ok=True)
    ctx=Path(args.contexts)
    meta=json.loads((ctx.parent/"contexts-manifest.json").read_text())
    if hashlib.sha256(ctx.read_bytes()).hexdigest()!=meta["contexts_sha256"]:
        raise ValueError("context artifact hash mismatch")
    if digest(qa.ANSWER_PROMPT)!=meta["answer_prompt_sha256"] or digest(qa.JUDGE_PROMPT)!=meta["judge_prompt_sha256"]:
        raise ValueError("canonical prompt changed")
    records=read_rows(ctx)
    pairs=check_pairs(records)
    if len(pairs)!=meta["cohort"]:
        raise ValueError("cohort mismatch")
    if args.provider=="openai":
        if not os.environ.get("OPENAI_API_KEY") or not args.max_usd or not args.price_in or not args.price_out:
            raise ValueError("key, approved max USD and verified current input/output prices required")
        model=BudgetModel(args.out/"requests.private.jsonl",args.max_usd,args.price_in,args.price_out)
    else:
        model=qa.LLM("mock","mock",None)
    metrics=args.out/"metrics.jsonl"
    manifest=args.out/"score-input.json"
    cfg={"provider":args.provider,"model":MODEL if args.provider=="openai" else "mock",
         "context_hash":meta["contexts_sha256"],"answer_prompt_sha256":meta["answer_prompt_sha256"],
         "judge_prompt_sha256":meta["judge_prompt_sha256"],"output_cap":OUTPUT_CAP if args.provider=="openai" else None}
    if manifest.exists() and json.loads(manifest.read_text())!=cfg:
        raise ValueError("cannot resume a different configuration")
    if not manifest.exists():
        manifest.write_text(json.dumps(cfg,indent=2)+"\n")
    rows=read_rows(metrics) if metrics.exists() else []
    seen={(r["qid"],r["system"]) for r in rows}
    if len(seen)!=len(rows) or not seen<={(r["qid"],r["system"]) for r in records}:
        raise ValueError("incompatible existing metrics")
    for r in records:
        key=(r["qid"],r["system"])
        if key in seen:
            continue
        metric=score_one(r,model)
        rows.append(metric)
        append(metrics,metric)
        if len(rows)%25==0:
            print(f"scored {len(rows)}/{len(records)}",flush=True)
    usage=([r for r in model.cache.values()] if args.provider=="openai" else [])
    result={"config":cfg,"api_cost_usd":model.spent if args.provider=="openai" else 0,
        "api_usage":{"calls":len(usage),"input_tokens":sum(r["input_tokens"] for r in usage),
            "output_tokens":sum(r["output_tokens"] for r in usage),
            "response_models":sorted({r["response_model"] for r in usage})},
        "metrics":summarize(rows)}
    (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("contexts")
    a.add_argument("--data",type=Path,required=True)
    a.add_argument("--audit",type=Path)
    a.add_argument("--model-dir",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a=sub.add_parser("score")
    a.add_argument("--contexts",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--provider",choices=["mock","openai"],default="mock")
    a.add_argument("--max-usd",type=float,default=None)
    a.add_argument("--price-in",type=float,default=None,help="USD per million uncached input tokens")
    a.add_argument("--price-out",type=float,default=None,help="USD per million output tokens")
    args=p.parse_args()
    if args.command=="contexts":
        prepare(args)
    else:
        if args.provider=="openai" and any(v is None or not math.isfinite(v) or v<=0 for v in (args.max_usd,args.price_in,args.price_out)):
            p.error("positive, finite cap and prices required")
        score(args)


if __name__=="__main__":
    main()
