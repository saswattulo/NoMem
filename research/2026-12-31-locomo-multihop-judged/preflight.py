"""Recheck paired contexts, evidence and uncached prices locally. No API client."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
from collections import Counter
from pathlib import Path

import tiktoken
import run


def check(args):
    folder = args.scratch / "multihop-contexts"
    path = folder / "contexts.private.jsonl"
    meta = json.loads((folder / "contexts-manifest.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["contexts_sha256"]
    assert run.digest(run.qa.ANSWER_PROMPT) == meta["answer_prompt_sha256"]
    assert run.digest(run.qa.JUDGE_PROMPT) == meta["judge_prompt_sha256"]
    rows = run.read_rows(path)
    pairs = run.check_pairs(rows)
    assert len(pairs) == meta["cohort"] == 282 and len(rows) == 564
    assert {r["conv"] for r in rows} == set(range(10))
    assert all(run.digest(r["context"]) == r["context_sha256"] for r in rows)
    assert all(
        r["context_tokens"] <= 4000 and 1 <= r["search_calls"] <= 5 for r in rows
    )
    mock = json.loads((args.scratch / "multihop-mock" / "summary.json").read_text())
    assert mock["config"]["context_hash"] == meta["contexts_sha256"]
    assert mock["config"]["provider"] == "mock" and not mock["api_usage"]["calls"]
    enc = tiktoken.encoding_for_model(run.MODEL)
    a = [len(enc.encode(run.qa._answer_req(r)[0])) for r in rows]
    j = [len(enc.encode(run.qa._judge_req(r, "")[0])) for r in rows]
    # One chat message per call. Planning assumptions only, not invoiced usage.
    n = len(rows)
    prompt = sum(a + j) + n * (2 * 8 + 16)
    completion = n * (16 + 8)
    reserve = sum(math.ceil(1.1 * k + 128) for k in a + [v + run.OUTPUT_CAP for v in j])
    pricing = dict(
        model=run.MODEL,
        input_per_million=args.price_in,
        output_per_million=args.price_out,
        reader_prompt_tokens=sum(a),
        empty_answer_judge_tokens=sum(j),
        uncached_input_estimate=prompt,
        output_estimate=completion,
        uncached_calls=2 * n,
        unique_reader_requests=len({run.qa._answer_req(r) for r in rows}),
        projected_usd=(prompt * args.price_in + completion * args.price_out) / 1e6,
        padded_usd=(reserve * args.price_in + 2 * n * run.OUTPUT_CAP * args.price_out)
        / 1e6,
    )
    evidence = {}
    for mode in run.MODES:
        group = [r for r in rows if r["system"] == mode]
        supported = [r for r in group if r["gold_n"]]
        times = sorted(r["retrieval_ms"] for r in group)
        evidence[mode] = dict(
            eligible=len(supported),
            audit_flags=Counter(r["audit_flag"] or "none" for r in group),
            calls=Counter(r["search_calls"] for r in group),
            mean_tokens=statistics.mean(r["context_tokens"] for r in group),
            max_tokens=max(r["context_tokens"] for r in group),
            median_ms=statistics.median(times),
            p95_ms=times[math.ceil(0.95 * len(times)) - 1],
            candidate_pct=100
            * statistics.mean(r["retrieved_n"] / r["gold_n"] for r in supported),
            packed_pct=100
            * statistics.mean(r["packed_n"] / r["gold_n"] for r in supported),
            complete=sum(r["packed_n"] == r["gold_n"] for r in supported),
        )
    meta.update(
        pricing=pricing,
        evidence=evidence,
        python=platform.python_version(),
        dependencies={
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "model2vec",
                "model2vec-rs",
                "tiktoken",
                "openai",
                "tokenizers",
            ]
        },
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--price-in", type=float, required=True)
    parser.add_argument("--price-out", type=float, required=True)
    check(parser.parse_args())
