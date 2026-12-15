"""Run every benchmark and print a compact one-line-per-metric summary.

Usage:
    python benchmarks/run_all.py [--label NAME] [--quick] [--embedder model2vec|hashing|MODEL]
                                 [--longmemeval-limit N] [--postgres URL]

Runs LoCoMo retrieval, LongMemEval retrieval (an even spread of 100 of its 470
answerable questions by default; ``--longmemeval-limit 0`` runs all of them,
~25 minutes), the scale/invariant stress test and the updated-facts
(contradiction) benchmark.

``--postgres URL`` runs everything on :class:`~nomem.pg_store.PostgresStore`
instead of SQLite: each memory the benchmarks create gets its own fresh schema
in that database (dropped when the next one starts), as each gets its own
in-memory SQLite store by default. Scores should match the SQLite run.

Writes full results to benchmarks/results/<label>.json (git-ignored).
"""

from __future__ import annotations

import argparse
import atexit
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import locomo_bench  # noqa: E402
import longmemeval_bench  # noqa: E402
import stress  # noqa: E402
import updates_bench  # noqa: E402


def make_embedder(name: str):
    from nomem.embed import HashingEmbedder, Model2VecEmbedder

    if name == "hashing":
        return HashingEmbedder()
    if name == "model2vec":
        return Model2VecEmbedder()
    return Model2VecEmbedder(name)


def use_postgres(url: str) -> None:
    """Make every benchmark's ``NoMem`` use a fresh Postgres schema (see module docs)."""
    import psycopg

    from nomem import NoMem
    from nomem.pg_store import PostgresStore

    prefix = f"bench_{int(time.time())}_"
    state = {"n": 0, "last": None}

    def drop_last() -> None:
        last = state["last"]
        if last is not None:
            last.close()
            with psycopg.connect(url, autocommit=True) as c:
                c.execute(f'DROP SCHEMA IF EXISTS "{last.schema}" CASCADE')
            state["last"] = None

    class PgNoMem(NoMem):
        def __init__(self, *a, **kw):
            if "db" not in kw:
                drop_last()
                state["n"] += 1
                kw["db"] = state["last"] = PostgresStore(url, schema=f"{prefix}{state['n']}")
            super().__init__(*a, **kw)

    for mod in (locomo_bench, longmemeval_bench, stress, updates_bench):
        mod.NoMem = PgNoMem
    atexit.register(drop_last)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="latest")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--embedder", help="model2vec (potion-base-8M), hashing, or a Model2Vec model id/path")
    ap.add_argument("--vector-weight", type=float, help="override the vector ranker's RRF weight")
    ap.add_argument("--longmemeval-limit", type=int,
                    help="LongMemEval questions to run (default 100, 30 with --quick; 0 = all)")
    ap.add_argument("--postgres", metavar="URL", help="run on Postgres (a fresh schema per memory) instead of SQLite")
    ap.add_argument("--no-captions", action="store_true", help="LoCoMo: spoken text only, no photo captions")
    args = ap.parse_args()
    import locomo_text
    locomo_text.CAPTIONS = not args.no_captions

    if args.postgres:
        use_postgres(args.postgres)
    mem_kwargs = {}
    if args.embedder:
        mem_kwargs["embedder"] = make_embedder(args.embedder)
    if args.vector_weight is not None:
        from nomem.retrieval import RetrievalConfig
        cfg = RetrievalConfig()
        cfg.weights["vector"] = args.vector_weight
        mem_kwargs["retrieval"] = cfg

    out = {"label": args.label, "embedder": args.embedder, "vector_weight": args.vector_weight,
           "store": "postgres" if args.postgres else "sqlite"}
    if locomo_bench.DEFAULT_DATA.exists():
        out["locomo"] = locomo_bench.run(mem_kwargs=mem_kwargs)
    else:
        print("(LoCoMo data missing, skipping; see benchmarks/README.md)")
    if longmemeval_bench.DEFAULT_DATA.exists():
        limit = args.longmemeval_limit
        if limit is None:
            limit = 30 if args.quick else 100
        out["longmemeval"] = longmemeval_bench.run(limit=limit or None, mem_kwargs=mem_kwargs)
    else:
        print("(LongMemEval data missing, skipping; see benchmarks/README.md)")
    out["stress"] = stress.run(args.quick, mem_kwargs=mem_kwargs)
    out["updates"] = updates_bench.run(mem_kwargs=mem_kwargs)

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{args.label}.json").write_text(json.dumps(out, indent=2))

    if "locomo" in out:
        lo = out["locomo"]
        o = lo["overall"]
        print(f"LoCoMo ({lo['questions']} q, {lo['budget']} tok): "
              f"search R@5 {o['r@5']}  R@10 {o['r@10']}  context recall {o['ctx']}")
        for cat, d in lo["by_category"].items():
            print(f"  {cat:<12} R@5 {d['r@5']:>5}  R@10 {d['r@10']:>5}  ctx {d['ctx']:>5}")
        print(f"  latency ms: {lo['latency_ms']}  avg ctx tokens {lo['avg_context_tokens']}")
    if "longmemeval" in out:
        lm = out["longmemeval"]
        o = lm["overall"]
        print(f"LongMemEval ({lm['questions']} q, {lm['turns_ingested']} turns, {lm['budget']} tok): "
              f"session R@5 {o['session r@5']}  all@5 {o['session all@5']}  "
              f"turn R@5 {o['turn r@5']}  R@10 {o['turn r@10']}  context recall {o['ctx']}")
        for t, d in lm["by_type"].items():
            print(f"  {t:<26} n {d['n']:>3}  sess R@5 {d['session r@5']:>5}  "
                  f"turn R@5 {d['turn r@5']:>5}  R@10 {d['turn r@10']:>5}  ctx {d['ctx']:>5}")
        print(f"  latency ms: {lm['latency_ms']}  avg ctx tokens {lm['avg_context_tokens']}")
    for s in out["stress"]["scale"]:
        print(f"scale {s['messages']:>6}: ingest {s['ingest_msgs_per_s']}/s  "
              f"query p50 {s['query_p50_ms']}ms p95 {s['query_p95_ms']}ms  planted {s['planted_recall']}")
    inv = out["stress"]["invariants"]
    print(f"invariants: {inv['invariant_trials']} trials, {inv['violations']} violations")
    up = out["updates"]
    for name in ("tuned", "dev", "dev2", "dev3", "dev4", "neg_dev", "neg_heldout"):
        u = up[name]
        print(f"updated facts ({name}): detected {u['detected']}/{u['updates']}  "
              f"both surfaced {u['both_surfaced']}%  false flags {u['false_flags']}/{u['controls']}")
    if up.get("locomo"):
        lf = up["locomo"]
        print(f"LoCoMo conflicts flagged: {lf['conflicts']} in {lf['messages']} turns ({lf['per_1k_messages']}/1k)")


if __name__ == "__main__":
    main()
