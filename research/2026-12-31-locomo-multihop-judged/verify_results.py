"""Offline verification against private inputs and successful requests. No API access."""

import hashlib
import json
import math
import sys
from pathlib import Path
import run

scratch = Path(sys.argv[1])
path = scratch / "multihop-contexts" / "contexts.private.jsonl"
paid = scratch / "multihop-paid"
metadata = json.loads(Path(__file__).with_name("preflight.json").read_text())
assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["contexts_sha256"]
records = run.read_rows(path)
assert len(run.check_pairs(records)) == 282
journal = run.read_rows(paid / "requests.private.jsonl")
assert journal[0] == dict(
    status="config",
    model=run.MODEL,
    max_completion_tokens=256,
    input_usd_per_million=0.15,
    output_usd_per_million=0.6,
)
cache = {}
spent = 0
for start, end in zip(journal[1::2], journal[2::2], strict=True):
    assert start["status"] == "started" and end["status"] == "success"
    assert start["key"] == end["key"] and end["key"] not in cache
    assert spent + start["reserved_usd"] <= 0.75
    assert end["finish_reason"] == "stop"
    spent += (0.15 * end["input_tokens"] + 0.6 * end["output_tokens"]) / 1e6
    cache[end["key"]] = end
seen = set()


def offline(prompt, role="user", json_mode=False):
    key = run.digest([run.MODEL, role, json_mode, prompt])
    seen.add(key)
    return cache[key]["text"]


rows = [run.score_one(r, offline) for r in records]
assert seen == cache.keys() and rows == run.read_rows(paid / "metrics.jsonl")
report = json.loads((paid / "summary.json").read_text())
assert run.summarize(rows) == report["metrics"]
assert math.isclose(spent, report["api_cost_usd"]) and spent <= 0.75
assert report["api_usage"] == dict(
    calls=len(cache),
    response_models=sorted({r["response_model"] for r in cache.values()}),
    **{k: sum(r[k] for r in cache.values()) for k in ["input_tokens", "output_tokens"]},
)
for mode in run.MODES:
    rr = [r for r in rows if r["system"] == mode]
    print(mode, sum(r["correct"] for r in rr))
    for kind, condition in [
        (
            "candidate",
            lambda r: r["packed_n"] < r["gold_n"] and r["retrieved_n"] < r["gold_n"],
        ),
        (
            "packing",
            lambda r: r["packed_n"] < r["gold_n"] and r["retrieved_n"] == r["gold_n"],
        ),
        ("complete", lambda r: r["packed_n"] == r["gold_n"]),
    ]:
        ids = [r["qid"] for r in rr if not r["correct"] and condition(r)]
        print(kind, len(ids), ids[:2])
print(len(rows), len(cache), spent)
