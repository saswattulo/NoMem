"""Same reader/judge implementation as PR #103, with subject_union as the candidate.

Paid calls must be explicitly approved for this experiment. Mock is smoke only.
"""
import argparse, hashlib, json, math, os, random, statistics, time
from collections import defaultdict
from pathlib import Path
from judge_contexts import digest, qa, MODES
MODEL="gpt-4o-mini"
OUTPUT_CAP=256
EXPECTED_SNAPSHOT="gpt-4o-mini-2024-07-18"

def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def append(path, row):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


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


def load_prior(path):
    """Read, never alter, the verified PR103 private request journal."""
    if path is None:
        return {}, None
    rows=read_rows(path)
    if not rows or rows[0].get("status")!="config" or rows[0].get("model")!=MODEL or rows[0].get("max_completion_tokens")!=OUTPUT_CAP:
        raise ValueError("prior journal model or completion limit mismatch")
    successes={r["key"]:r for r in rows if r["status"]=="success"}
    started={r["key"] for r in rows if r["status"]=="started"}
    if started!=successes.keys() or len(successes)!=sum(r["status"]=="success" for r in rows):
        raise ValueError("prior journal is incomplete or has duplicate successes")
    if any(r.get("response_model")!=EXPECTED_SNAPSHOT or r.get("finish_reason")!="stop" for r in successes.values()):
        raise ValueError("prior journal snapshot or finish reason mismatch")
    return successes,hashlib.sha256(Path(path).read_bytes()).hexdigest()


class BudgetModel:
    """Sequential, no automatic retries. Journal attempts and actual provider usage."""
    def __init__(self, journal, cap, price_in, price_out, prior_journal=None):
        import tiktoken
        from openai import OpenAI
        self.client = OpenAI(max_retries=0, timeout=120)
        self.enc = tiktoken.encoding_for_model(MODEL)
        self.journal = journal
        self.prior, prior_sha = load_prior(prior_journal)
        self.cap, self.price_in, self.price_out = cap, price_in, price_out
        records = read_rows(journal) if journal.exists() else []
        cfg={"status":"config","model":MODEL,"max_completion_tokens":OUTPUT_CAP,
             "input_usd_per_million":price_in,"output_usd_per_million":price_out,"prior_journal_sha256":prior_sha,"expected_snapshot":EXPECTED_SNAPSHOT}
        if records and records[0]!=cfg:
            raise ValueError("journal model/price configuration changed")
        if not records:
            append(journal,cfg)
        self.cache = {r["key"]:r for r in records if r["status"] in {"success","reused"}}
        started = {r["key"] for r in records if r["status"]=="started"}
        if started - self.cache.keys():
            raise RuntimeError("unresolved prior request; reconcile provider usage before resuming")
        if any(r["finish_reason"]!="stop" or r["response_model"]!=EXPECTED_SNAPSHOT for r in self.cache.values()):
            raise RuntimeError("journal contains a non-stop response; inspect before resuming")
        self.spent=sum(r["cost_usd"] for r in self.cache.values() if r["status"]=="success")
        self.prior_sha=prior_sha

    def estimate(self,prompt):
        # Conservative estimate, not a provider-guaranteed input-token upper bound.
        n=math.ceil(1.1*len(self.enc.encode(prompt))+128)
        return (n*self.price_in+OUTPUT_CAP*self.price_out)/1e6

    def __call__(self,prompt,role="user",json_mode=False):
        key=digest([MODEL,role,json_mode,prompt])
        if key in self.cache:
            return self.cache[key]["text"]
        if key in self.prior:
            # Exact request identity: model, role, JSON mode, full prompt;
            # prior journal config and actual response snapshot validated above.
            row=dict(self.prior[key],status="reused",cost_usd=0.0)
            append(self.journal,row); self.cache[key]=row
            return row["text"]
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
        if self.spent>self.cap or row["finish_reason"]!="stop" or row["response_model"]!=EXPECTED_SNAPSHOT:
            raise RuntimeError("cap exceeded, truncated response, or snapshot mismatch; stop and report")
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
    result["paired"]={"J_delta_pp":result["subject_union"]["J"]-result["baseline"]["J"],
        "J_95ci_pp":[boot[125],boot[4874]] if len(clusters)>1 else None,
        "conversations":len(clusters),
        "wrong_to_right":sum(not p["baseline"]["correct"] and p["subject_union"]["correct"] for p in by.values()),
        "right_to_wrong":sum(p["baseline"]["correct"] and not p["subject_union"]["correct"] for p in by.values())}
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
        model=BudgetModel(args.out/"requests.private.jsonl",args.max_usd,args.price_in,args.price_out,args.prior_journal)
    else:
        model=qa.LLM("mock","mock",None)
    metrics=args.out/"metrics.jsonl"
    manifest=args.out/"score-input.json"
    cfg={"provider":args.provider,"model":MODEL if args.provider=="openai" else "mock",
         "context_hash":meta["contexts_sha256"],"answer_prompt_sha256":meta["answer_prompt_sha256"],
         "judge_prompt_sha256":meta["judge_prompt_sha256"],"output_cap":OUTPUT_CAP if args.provider=="openai" else None, "prior_journal_sha256":model.prior_sha if args.provider=="openai" else None}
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
    usage=([r for r in model.cache.values() if r["status"]=="success"] if args.provider=="openai" else [])
    reused=([r for r in model.cache.values() if r["status"]=="reused"] if args.provider=="openai" else [])
    result={"config":cfg,"api_cost_usd":model.spent if args.provider=="openai" else 0,
        "api_usage":{"calls":len(usage),"prior_reused_requests":len(reused),"input_tokens":sum(r["input_tokens"] for r in usage),
            "output_tokens":sum(r["output_tokens"] for r in usage),
            "response_models":sorted({r["response_model"] for r in usage})},
        "metrics":summarize(rows),
        "evaluation_conversations_only":summarize([r for r in rows if r["conv"]>=3])}
    (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--provider",choices=["mock","openai"],default="mock")
    p.add_argument("--max-usd",type=float)
    p.add_argument("--price-in",type=float)
    p.add_argument("--price-out",type=float)
    p.add_argument("--prior-journal",type=Path,help="verified read-only PR103 private request journal")
    p.add_argument("--approved-paid-run",action="store_true",
                   help="set only after owner approves this experiment and its cost ceiling")
    a=p.parse_args()
    if a.provider=="openai":
        if not a.approved_paid_run or any(v is None or not math.isfinite(v) or v<=0 for v in (a.max_usd,a.price_in,a.price_out)):
            p.error("separate owner approval, positive finite cap and verified rates required")
    os.umask(0o077)
    score(a)
if __name__=="__main__":main()
