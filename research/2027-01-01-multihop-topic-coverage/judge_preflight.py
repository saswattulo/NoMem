"""Offline request-key reuse and cost preflight for the canonical judge run."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from judge_score import read_rows, check_pairs, load_prior, digest, qa, MODEL, OUTPUT_CAP

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contexts",type=Path,required=True)
    p.add_argument("--prior-journal",type=Path)
    p.add_argument("--price-in",type=float,required=True)
    p.add_argument("--price-out",type=float,required=True)
    a=p.parse_args()
    if any(not math.isfinite(x) or x<=0 for x in (a.price_in,a.price_out)):
        p.error("provide positive verified USD per million token prices")
    meta=json.loads((a.contexts.parent/"contexts-manifest.json").read_text())
    if hashlib.sha256(a.contexts.read_bytes()).hexdigest()!=meta["contexts_sha256"]:
        raise ValueError("context hash mismatch")
    if digest(qa.ANSWER_PROMPT)!=meta["answer_prompt_sha256"] or digest(qa.JUDGE_PROMPT)!=meta["judge_prompt_sha256"]:
        raise ValueError("prompt hash mismatch")
    import tiktoken
    enc=tiktoken.encoding_for_model(MODEL)
    rows=read_rows(a.contexts);pairs=check_pairs(rows)
    if len(pairs)!=282:raise ValueError("canonical cohort mismatch")
    prior,prior_sha=load_prior(a.prior_journal)
    exact_requests={};unknown_judge=[];prior_keys=set();missing_readers=set()
    for row in rows:
        prompt,role,jmode=qa._answer_req(row)
        key=digest([MODEL,role,jmode,prompt])
        if key in prior:
            prior_keys.add(key)
            jp,jr,jm=qa._judge_req(row,prior[key]["text"])
            jk=digest([MODEL,jr,jm,jp])
            if jk in prior:
                prior_keys.add(jk)
            else:
                exact_requests[jk]=len(enc.encode(jp))
        else:
            exact_requests[key]=len(enc.encode(prompt));missing_readers.add(key)
            # No generated output exists yet. Estimate judge using empty
            # answer plus maximum reader completion allocation, and reserve
            # each occurrence (pessimistic; later keys may coincide).
            jp,_,_=qa._judge_req(row,"")
            unknown_judge.append(len(enc.encode(jp))+OUTPUT_CAP)
    input_est=sum(math.ceil(1.1*n+128) for n in [*exact_requests.values(),*unknown_judge])
    calls=len(exact_requests)+len(unknown_judge)
    out_cap=calls*OUTPUT_CAP
    print(json.dumps(dict(cohort=len(pairs),prior_journal_sha256=prior_sha,
        reusable_request_keys=len(prior_keys),new_unique_reader_requests=len(missing_readers),
        maximum_new_calls_estimate=calls,padded_input_tokens=input_est,allocated_output_tokens=out_cap,
        padded_cost_estimate_usd=(input_est*a.price_in+out_cap*a.price_out)/1e6,
        input_price_per_million=a.price_in,output_price_per_million=a.price_out,
        api_calls=0,disclaimer="Client-side conservative allocation, not provider-enforced cost ceiling."),indent=2))
if __name__=="__main__": main()
