"""Cross-session recall on LoCoMo and LongMemEval (retrieval only, no LLM).

The other benchmarks load a whole history into one NoMem session. Real
agents see it as many conversations: each LoCoMo session and each
LongMemEval haystack session is a chat of its own, and the question arrives
in a new one. This benchmark stores each source session as its own NoMem
session (same ``user_id``) and compares:

- ``one-session``  everything in one session (what the other benchmarks do)
- ``scope=session`` split sessions, asked from the *last* session with the
                   default scope: only that session's evidence can be found
- ``scope=user``   split sessions, asked from a *new, empty* session with
                   ``scope="user"``: every earlier session is searched

``scope=user`` should match ``one-session`` closely. It can differ because
neighbouring turns are no longer linked across a session boundary, and
because the recent window of a new session is empty.

Metrics: evidence recall@k of ``search`` (k = 5, 10) and ``ctx``, the share of
evidence turns that make it into ``build_context`` at the token budget.

    python benchmarks/cross_session_bench.py                 # both datasets
    python benchmarks/cross_session_bench.py --lme-limit 100 # LongMemEval sample
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nomem import NoMem  # noqa: E402
from nomem.store import SQLiteStore  # noqa: E402
from nomem.tokens import ApproxCounter  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from locomo_text import turn_text  # noqa: E402

DATA = Path(__file__).parent / "data"
KS = (5, 10)
MODES = ("one-session", "scope=session", "scope=user")


def _mean(xs):
    return round(100 * statistics.fmean(xs), 1) if xs else 0.0


def _score(mem: NoMem, q: str, ev: list, budget: int, acc: dict, scope=None) -> None:
    ev_ids = {m.id for m in ev}
    hits = [m.id for m in mem.search(q, max(KS), scope=scope)]
    for k in KS:
        acc[f"r@{k}"].append(len(ev_ids & set(hits[:k])) / len(ev_ids))
    res = mem.build_context(query=q, scope=scope)
    assert res.tokens_used <= budget
    acc["ctx"].append(sum(1 for m in ev if m.content in res.text) / len(ev))


def _blank():
    return {f"r@{k}": [] for k in KS} | {"ctx": []}


# -- LoCoMo ------------------------------------------------------------------


def _locomo_sessions(conv: dict):
    from locomo_bench import _parse_session_time
    n = 1
    while f"session_{n}" in conv:
        base = _parse_session_time(conv[f"session_{n}_date_time"])
        yield f"s{n}", [(t["dia_id"], turn_text(t), base + i * 30)
                        for i, t in enumerate(conv[f"session_{n}"])]
        n += 1


def locomo(budget: int = 1000, embedder=None) -> dict:
    data = json.loads((DATA / "locomo10.json").read_text())
    out = {m: _blank() for m in MODES}
    counts = []
    for ci, sample in enumerate(data):
        conv = sample["conversation"]
        sessions = list(_locomo_sessions(conv))
        counts.append(len(sessions))
        kw = dict(max_tokens=budget, counter=ApproxCounter(), user_id=f"u{ci}", embedder=embedder, guard_memories=False)
        # one-session
        one = NoMem(session_id="all", **kw)
        one_by = {d: one.add("user", text, timestamp=ts) for _, turns in sessions for d, text, ts in turns}
        # split
        store = SQLiteStore(":memory:")
        split_by, last = {}, None
        for sid, turns in sessions:
            last = NoMem(session_id=sid, db=store, **kw)
            for d, text, ts in turns:
                split_by[d] = last.add("user", text, timestamp=ts)
        fresh = NoMem(session_id="new-chat", db=store, **kw)
        for qa in sample["qa"]:
            if qa.get("category") not in (1, 2, 3, 4):
                continue
            ev_d = [e for e in qa.get("evidence", []) if e in one_by]
            if not ev_d:
                continue
            q = qa["question"]
            _score(one, q, [one_by[e] for e in ev_d], budget, out["one-session"])
            _score(last, q, [split_by[e] for e in ev_d], budget, out["scope=session"], "session")
            _score(fresh, q, [split_by[e] for e in ev_d], budget, out["scope=user"], "user")
        one.close()
        store.close()
    n = len(out["one-session"]["ctx"])
    return {"questions": n, "sessions_per_user": round(statistics.fmean(counts), 1)} | {
        m: {k: _mean(v) for k, v in d.items()} for m, d in out.items()}


# -- LongMemEval ---------------------------------------------------------------


def longmemeval(limit: int = 100, budget: int = 1000, embedder=None) -> dict:
    from longmemeval_bench import _clock, _parse_date, select
    data = json.loads((DATA / "longmemeval_s_cleaned.json").read_text())
    items = select(data, limit or None)
    out = {m: _blank() for m in MODES}
    per_user_sessions = []
    t0 = time.perf_counter()
    for qi, item in enumerate(items):
        kw = dict(max_tokens=budget, counter=ApproxCounter(), user_id=f"u{qi}", embedder=embedder, guard_memories=False)
        one = NoMem(session_id="all", **kw)
        store = SQLiteStore(":memory:")
        ev_one, ev_split, last = [], [], None
        hay = list(zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]))
        per_user_sessions.append(len(hay))
        for sid, date, turns in hay:
            base = _parse_date(date)
            last = NoMem(session_id=str(sid), db=store, **kw)
            for i, t in enumerate(turns):
                a = one.add(t["role"], t["content"], timestamp=base + i * 30)
                b = last.add(t["role"], t["content"], timestamp=base + i * 30)
                if t.get("has_answer"):
                    ev_one.append(a)
                    ev_split.append(b)
        fresh = NoMem(session_id="new-chat", db=store, **kw)
        if ev_one:
            with _clock(_parse_date(item["question_date"])):
                q = item["question"]
                _score(one, q, ev_one, budget, out["one-session"])
                _score(last, q, ev_split, budget, out["scope=session"], "session")
                _score(fresh, q, ev_split, budget, out["scope=user"], "user")
        one.close()
        store.close()
        if (qi + 1) % 25 == 0:
            print(f"  lme {qi + 1}/{len(items)} ({time.perf_counter() - t0:.0f}s)", file=sys.stderr)
    return {"questions": len(out["one-session"]["ctx"]),
            "sessions_per_user": round(statistics.fmean(per_user_sessions), 1)} | {
        m: {k: _mean(v) for k, v in d.items()} for m, d in out.items()}


def main() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--lme-limit", type=int, default=100, help="LongMemEval questions (0 = all 470)")
    ap.add_argument("--skip-lme", action="store_true")
    ap.add_argument("--embedder", help="model2vec, hashing, or a Model2Vec model id (default: none)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    emb = None
    if args.embedder:
        from run_all import make_embedder
        emb = make_embedder(args.embedder)
    res = {}
    if (DATA / "locomo10.json").exists():
        res["locomo"] = locomo(args.budget, emb)
        print(json.dumps({"locomo": res["locomo"]}, indent=2))
    if not args.skip_lme and (DATA / "longmemeval_s_cleaned.json").exists():
        res["longmemeval"] = longmemeval(args.lme_limit, args.budget, emb)
        print(json.dumps({"longmemeval": res["longmemeval"]}, indent=2))
    if not res:
        sys.exit("no data found; see benchmarks/README.md")
    if args.json:
        args.json.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
