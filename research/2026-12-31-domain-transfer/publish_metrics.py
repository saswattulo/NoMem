"""Verify final matrices and release only an explicit metric allowlist."""

import gzip
import json
import hashlib
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from compare import cluster_ci, pair, read
from run import summary
from sources import digest

ROOT = Path(sys.argv[1])
OUT = Path("results")
OUT.mkdir(exist_ok=True)


def save(name, d):
    (OUT / name).write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def stats(rows):
    pos = [x for x in rows if x["gold_n"]]
    d = summary(rows)
    assert all(
        x["hits"] <= x["gold_n"] and x["tokens"] <= 4000 and x["candidates"] <= 200
        for x in rows
    )
    d["expanded"] = sum(x["profile_expanded"] for x in rows)
    d["gaps"] = dict(
        Counter(
            "complete"
            if x["all_evidence"]
            else ("candidate" if x["r200"] < 1 else "packing")
            for x in pos
        )
    )
    if "location_n" in rows[0]:
        for k in ("location_recall", "location_complete", "location_r200"):
            d[k] = st.mean(x[k] for x in rows)
    return d


def arm_stats(rows):
    d = stats(rows)
    groups = {x["corpus_id"]: x for x in rows}
    ing = sum(x["ingest_ms"] for x in groups.values())
    d.update(
        ingest_total_ms=ing,
        spans_per_second=sum(x["spans"] for x in groups.values()) * 1000 / ing,
        search_p50_ms=st.median(x["search_ms"] for x in rows),
    )
    for first in (True, False):
        times = [x["context_ms"] for x in rows if x["first_query"] == first]
        d["first_p50" if first else "later_p50"] = st.median(times) if times else None
    for key, fn in [
        ("label", lambda r: r["label"]),
        (
            "evidence_count",
            lambda r: str(min(3, r["gold_n"])) if r["gold_n"] < 3 else "3+",
        ),
    ]:
        d[key] = {
            v: stats([r for r in rows if fn(r) == v])
            for v in sorted(set(map(fn, rows)))
        }
    return d


def compare(rows):
    pairs = pair(rows["P"], rows["V"])
    d = {}
    for name, selector in [
        ("all", lambda r: True),
        ("expanded", lambda r: r["profile_expanded"]),
        ("unchanged", lambda r: not r["profile_expanded"]),
    ]:
        part = [(x, y) for x, y in pairs if selector(y)]
        if not part:
            continue
        keys = ["r5", "r20", "r200", "context_recall", "all_evidence", "tokens"]
        if "location_n" in part[0][0]:
            keys += ["location_recall", "location_complete", "location_r200"]
        d[name] = {k: cluster_ci(part, k) for k in keys}
        d[name]["n"] = len(part)
        d[name]["positive"] = sum(x["gold_n"] > 0 for x, y in part)
        d[name]["changes"] = dict(
            Counter(
                "improved"
                if x["hits"] < y["hits"]
                else "lost"
                if x["hits"] > y["hits"]
                else "tie"
                for x, y in part
                if x["gold_n"]
            )
        )
        if name == "unchanged":
            assert all(all(x[k] == y[k] for k in keys) for x, y in part)
    return d


for domain in sys.argv[2:] or ["legal", "finance"]:
    groups = set()
    manifest = json.loads(
        Path(
            "cohort.json" if domain == "legal" else "finance-manifest.json"
        ).read_text()
    )
    for split in ["dev", "test"]:
        name = f"{domain}-{split}"
        src = ROOT / (name + ".jsonl")
        assert digest(src) == manifest[split]["sha256"]
        data = read(src)
        g = {r["group"] for r in data}
        assert not g & groups
        groups.update(g)
        expected = {
            (r["corpus_id"], q["id"]): (r["group"], len(set(q["gold"])), q["label"])
            for r in data
            for q in r["queries"]
        }
        metrics = {}
        arms = {}
        for arm in "RHPVS" if split == "dev" else "PV":
            directory = ROOT / (name + "-" + arm)
            meta = json.loads((directory / "summary.json").read_text())
            assert (
                meta["input_sha256"] == digest(src)
                and meta["seed"] == 20261231
                and meta["budget"] == 4000
            )
            assert (
                meta["counter"] == "OpenAICounter(encoding=o200k_base)"
                and meta["scope"] == "user"
            )
            assert meta["profile_sha256"] == (
                digest(Path(domain + ".json")) if arm == "V" else None
            )
            assert (
                meta["mode"]
                == dict(P="potion", V="potion", R="rules", H="hash", S="sentence")[arm]
            )
            rows = read(directory / "rows.jsonl")
            assert len(rows) == len(expected) == meta["overall"]["queries"]
            assert {
                (x["corpus_id"], x["qid"]): (x["group"], x["gold_n"], x["label"])
                for x in rows
            } == expected
            assert all(x["domain"] == domain and x["split"] == split for x in rows)
            for x in rows:
                assert set(x) <= set(
                    "domain split corpus_id group qid label gold_n r1 r5 r20 r200 context_recall all_evidence first_gold_rank candidates packed tokens budget mode profile_expanded search_ms context_ms ingest_ms spans first_query hits location_n location_recall location_r200 location_complete".split()
                )
                assert x["label"] in [
                    "Contradiction",
                    "Entailment",
                    "NotMentioned",
                    "numeric",
                    "date",
                    "other",
                ]
                x["group"] = f"g{sorted(g).index(x['group']):04d}"
                for k in ["corpus_id", "qid"]:
                    x[k] = hashlib.sha256((name + k + x[k]).encode()).hexdigest()[:16]
            arms[arm] = rows
            metrics[arm] = {
                k: v for k, v in meta.items() if k not in ("overall", "by_domain")
            }
            metrics[arm].update(arm_stats(rows))
            if domain == "legal":
                payload = "".join(
                    json.dumps(r, allow_nan=False) + "\n" for r in rows
                ).encode()
                (OUT / f"{name}-{arm}.jsonl.gz").write_bytes(
                    gzip.compress(payload, mtime=0)
                )
        save(name + ".json", {"arms": metrics, "paired": compare(arms)})
        for k, d in metrics.items():
            print(
                name,
                k,
                *[
                    round(d[t], 4) if d[t] != None else None
                    for t in ["context_recall", "all_evidence", "p95_context_ms"]
                ],
                d.get("location_recall"),
            )
