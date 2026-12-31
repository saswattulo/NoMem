"""Scale benchmark: one user with 100,000 real messages — no LLM, no network.

Builds a single-user store from the first N unique turns of LongMemEval's
haystack sessions (real chat text, one NoMem session per haystack session,
real dates), then answers LongMemEval questions against all of it with
``scope="user"``, so each question's evidence sits among ~100k distractors.

Each query phase runs in its own process (clean RSS) and reports:

- **vector recall vs exact**: overlap of the approximate (IVF) top-10 and
  top-100 with an exact cosine scan of the same index;
- **latency**: vector search alone, ``search(k=10)`` and ``build_context``,
  p50/p95, plus the cold first query (loading vectors and building the index);
- **evidence recall**: is a LongMemEval evidence turn (``has_answer``) in the
  top-10 of ``search`` / in the ``build_context`` output — exact vs IVF;
- **footprint**: peak and current RSS, vector-index bytes, SQLite file size
  and bytes per message.

Usage:
    python benchmarks/scale_bench.py                 # build 100k (once) + query exact and ivf
    python benchmarks/scale_bench.py --n 20000       # smaller store
    python benchmarks/scale_bench.py --json benchmarks/scale_results.json

Data: ``benchmarks/data/longmemeval_s_cleaned.json`` (see README). Building
100k messages takes ~20 minutes on 4 CPUs (the write path runs the full
annotation and conflict rules on every turn); the store is reused afterwards.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "benchmarks" / "data" / "longmemeval_s_cleaned.json"
WORK = ROOT / "benchmarks" / "data" / "scale"


def _ts(s: str) -> float:
    return datetime.strptime(s.split(" (")[0] + " " + s.split(") ")[-1], "%Y/%m/%d %H:%M").timestamp()


def _rss_mb(key: str = "VmRSS:") -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def _peak_mb() -> float:
    # VmHWM, not ru_maxrss: on Linux ru_maxrss survives fork+exec, so a
    # query process would report its parent's peak (the parsed dataset).
    hwm = _rss_mb("VmHWM:")
    if hwm == hwm:
        return hwm
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return round(1000 * xs[min(len(xs) - 1, int(p * len(xs)))], 2)


def _embedder(mode: str = "auto"):
    from nomem import IndexConfig
    from nomem.embed import Model2VecEmbedder

    return Model2VecEmbedder(index=IndexConfig(mode=mode))


# -- build -------------------------------------------------------------------

def build(n: int, db: Path, meta: Path) -> dict:
    from nomem import ApproxCounter, NoMem
    from nomem.store import SQLiteStore

    data = json.loads(DATA.read_text())
    if db.exists():
        db.unlink()
    db.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteStore(str(db))
    emb = _embedder()
    counter = ApproxCounter()
    seen: set[str] = set()
    sess_of: dict[str, list[int]] = {}
    evidence: dict[str, list[int]] = {}
    count, rates, t0, last = 0, [], time.perf_counter(), time.perf_counter()
    for item in data:
        for sid, date, turns in zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]):
            if count >= n:
                break
            if sid in seen:
                continue
            seen.add(sid)
            mem = NoMem(db=store, embedder=emb, user_id="u", session_id=sid, counter=counter, scope="user",
                        guard_memories=False)
            base = _ts(date)
            ids = []
            for j, t in enumerate(turns):
                if count >= n:
                    break
                msg = mem.add(t["role"], t["content"], timestamp=base + 60 * j)
                ids.append(msg.id)
                if t.get("has_answer"):
                    evidence.setdefault(sid, []).append(msg.id)
                count += 1
                if count % 10_000 == 0:
                    now = time.perf_counter()
                    rates.append({"at": count, "msgs_per_s": round(10_000 / (now - last))})
                    last = now
                    print(f"  built {count:,} messages ({rates[-1]['msgs_per_s']} msg/s)", flush=True)
            sess_of[sid] = ids
        if count >= n:
            break
    ingest_s = time.perf_counter() - t0
    store.close()

    # Questions whose every evidence session made it into the store whole.
    questions = []
    for item in data:
        ans = item["answer_session_ids"]
        if item["question_id"].endswith("_abs"):
            continue
        if all(s in sess_of for s in ans):
            ev = [i for s in ans for i in evidence.get(s, [])]
            if ev and all(len(sess_of[s]) == len(t) for s, t in zip(item["haystack_session_ids"], item["haystack_sessions"]) if s in ans):
                questions.append({"id": item["question_id"], "type": item["question_type"],
                                  "question": item["question"], "date": _ts(item["question_date"]),
                                  "evidence": ev})
    out = {"messages": count, "sessions": len(sess_of), "ingest_s": round(ingest_s, 1),
           "ingest_msgs_per_s": round(count / ingest_s), "ingest_rates": rates,
           "disk_mb": round(db.stat().st_size / 1e6, 1),
           "disk_bytes_per_msg": round(db.stat().st_size / count),
           "questions": questions}
    meta.write_text(json.dumps(out))
    return out


# -- query (one process per mode) ---------------------------------------------

def query(db: Path, meta: Path, mode: str, limit: int) -> dict:
    from nomem import ApproxCounter, NoMem
    from nomem.store import SQLiteStore

    info = json.loads(meta.read_text())
    qs = info["questions"][:limit]
    rss0 = _rss_mb()
    emb = _embedder(mode)
    store = SQLiteStore(str(db))
    mem = NoMem(db=store, embedder=emb, user_id="u", session_id="bench", counter=ApproxCounter(),
                scope="user", max_tokens=1000, guard_memories=False)
    rss_model = _rss_mb()

    t = time.perf_counter()
    emb.similar(store, "u", None, qs[0]["question"], 10)  # loads vectors (+ builds IVF)
    cold = time.perf_counter() - t
    index = emb.vector_index(store, "u", None)

    vec_lat, rec10, rec100, s_lat, c_lat = [], [], [], [], []
    s_hit = c_hit = 0
    by_type: dict[str, list[int]] = {}
    for q in qs:
        text = q["question"]
        t = time.perf_counter()
        approx = emb.similar(store, "u", None, text, 100)
        vec_lat.append(time.perf_counter() - t)
        exact = emb.similar(store, "u", None, text, 100, exact=True)
        a = [i for i, _ in approx]
        e = [i for i, _ in exact]
        rec10.append(len(set(a[:10]) & set(e[:10])) / max(1, len(e[:10])))
        rec100.append(len(set(a) & set(e)) / max(1, len(e)))

        ev = set(q["evidence"])
        t = time.perf_counter()
        hits = mem.search(text, 10)
        s_lat.append(time.perf_counter() - t)
        sh = bool(ev & {h.id for h in hits})
        s_hit += sh
        by_type.setdefault(q["type"], []).append(sh)

        t = time.perf_counter()
        res = mem.build_context(query=text)
        c_lat.append(time.perf_counter() - t)
        got = {e.ref for e in res.log if e.action == "retrieved"}
        c_hit += bool(ev & got)

    n = len(qs)
    out = {
        "mode": mode,
        "index": ("ivf" if index is not None and index.uses_ivf() else "exact"),
        "vectors": index.n if index is not None else 0,
        "questions": n,
        "cold_first_query_s": round(cold, 2),
        "vector_recall_at10_vs_exact": round(statistics.mean(rec10), 4),
        "vector_recall_at100_vs_exact": round(statistics.mean(rec100), 4),
        "vector_p50_ms": _pct(vec_lat, 0.5), "vector_p95_ms": _pct(vec_lat, 0.95),
        "search_p50_ms": _pct(s_lat, 0.5), "search_p95_ms": _pct(s_lat, 0.95),
        "build_context_p50_ms": _pct(c_lat, 0.5), "build_context_p95_ms": _pct(c_lat, 0.95),
        "evidence_in_search_top10": round(100 * s_hit / n, 1),
        "evidence_in_context": round(100 * c_hit / n, 1),
        "rss_mb": round(_rss_mb(), 1),
        "peak_rss_mb": round(_peak_mb(), 1),
        "rss_model_and_store_mb": round(rss_model - rss0, 1),
        "vector_index_mb": round(index.nbytes() / 1e6, 1) if index is not None else 0,
    }
    if index is not None and index.uses_ivf():
        out["ivf_nlist"] = len(index._centroids)
        out["ivf_nprobe"] = index._nprobe(len(index._centroids))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000, help="messages in the store")
    ap.add_argument("--questions", type=int, default=200)
    ap.add_argument("--modes", default="exact,ivf")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the store even if it exists")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--_query", help=argparse.SUPPRESS)
    args = ap.parse_args()

    db = WORK / f"scale_{args.n}.db"
    meta = WORK / f"scale_{args.n}.json"
    if args._query:
        print(json.dumps(query(db, meta, args._query, args.questions)))
        return
    if not DATA.exists():
        sys.exit(f"missing {DATA}; see benchmarks/README.md")
    if args.rebuild or not (db.exists() and meta.exists()):
        print(f"building a {args.n:,}-message store at {db} ...", flush=True)
        build(args.n, db, meta)
    info = json.loads(meta.read_text())
    result = {k: v for k, v in info.items() if k != "questions"}
    result["runs"] = []
    for mode in args.modes.split(","):
        p = subprocess.run([sys.executable, __file__, "--n", str(args.n), "--questions", str(args.questions),
                            "--_query", mode], capture_output=True, text=True, env=os.environ)
        if p.returncode:
            sys.exit(p.stderr)
        run = json.loads(p.stdout.strip().splitlines()[-1])
        print(json.dumps(run), flush=True)
        result["runs"].append(run)
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
