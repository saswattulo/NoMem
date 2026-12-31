"""Latency, footprint and cost per operation: NoMem vs Mem0 OSS on LoCoMo.

Quality benchmarks (``mem0_bench.py``, ``qa_bench.py``) say how good the
context is. This one says what it costs to get it:

* **Ingest latency**: wall time of each ``add`` (one LoCoMo turn), p50/p95/mean.
* **Retrieval latency**: ``search(q, k=10)`` per question, and the time to turn
  a question into a 1,000-token context (``build_context`` for NoMem; search
  then pack in rank order for both).
* **Footprint**: process RSS after start-up and after ingest, peak RSS, and the
  bytes the store occupies on disk (NoMem's SQLite file; Mem0's on-disk Qdrant
  collection plus its history SQLite file).
* **Cost**: LLM calls, prompt/completion tokens and dollars at the model's list
  price. NoMem makes no API calls, so its cost is CPU time only; Mem0 with
  ``infer=True`` calls the LLM once per ``add`` (mem0ai 2.x additive extraction).

Systems (one per process, so RSS is not shared):

* ``nomem``        NoMem with the Model2Vec ``potion-base-8M`` embedder (default install).
* ``nomem-kw``     NoMem keyword/annotation rankers only, no embedder (zero dependencies).
* ``mem0``         Mem0 OSS ``infer=False``: verbatim turns, Qdrant + BM25, no LLM.
* ``mem0-infer``   Mem0 OSS ``infer=True``: its real pipeline, an LLM extracts facts on
                   every add. Needs ``OPENAI_API_KEY``. Costs money: run it on a sample.

Both Mem0 modes use the same potion embedder as NoMem, so the embedding model
is held constant and Mem0's extra cost is its own (no OpenAI embedding calls).

Usage:
    pip install -e ".[embed]" "mem0ai[nlp]" psutil && python -m spacy download en_core_web_sm
    # everything, each system in its own process; mem0-infer on conversation 0 only
    python benchmarks/perf_bench.py --all --json benchmarks/results/perf.json
    # one system
    python benchmarks/perf_bench.py --system nomem --convs 0-9
    python benchmarks/perf_bench.py --system mem0-infer --convs 0 --llm gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MEM0_TELEMETRY", "False")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from locomo_text import turn_text  # noqa: E402

LOCOMO = ROOT / "benchmarks" / "data" / "locomo10.json"
CATEGORIES = {1, 2, 3, 4}
BUDGET = 1000
SEARCH_K = 10
POOL = 100  # hits fetched before packing, as mem0_bench.py does

# USD per 1M tokens: (input, cached input, output). OpenAI list prices.
PRICES = {
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1-nano": (0.10, 0.025, 0.40),
    "gpt-4o": (2.50, 1.25, 10.00),
}


def _rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux


def _dir_bytes(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _stats(xs: list[float]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)

    def pct(q):
        return round(1000 * s[min(len(s) - 1, int(q * len(s)))], 3)
    return {"n": len(s), "p50_ms": pct(.5), "p95_ms": pct(.95), "p99_ms": pct(.99),
            "mean_ms": round(1000 * statistics.fmean(s), 3), "total_s": round(sum(s), 2)}


def _parse_convs(spec: str, n: int) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [i for i in out if i < n]


class _Usage:
    """Counts tokens on every OpenAI chat completion Mem0 makes."""

    def __init__(self):
        self.calls = self.prompt = self.cached = self.completion = 0
        self.call_lat: list[float] = []

    def wrap(self, client):
        create = client.chat.completions.create

        def counted(*a, **kw):
            t0 = time.perf_counter()
            r = create(*a, **kw)
            self.call_lat.append(time.perf_counter() - t0)
            self.calls += 1
            u = getattr(r, "usage", None)
            if u is not None:
                self.prompt += u.prompt_tokens or 0
                self.completion += u.completion_tokens or 0
                det = getattr(u, "prompt_tokens_details", None)
                self.cached += (getattr(det, "cached_tokens", 0) or 0) if det else 0
            return r
        client.chat.completions.create = counted

    def cost(self, model: str) -> float | None:
        if model not in PRICES:
            return None
        pin, pcached, pout = PRICES[model]
        return ((self.prompt - self.cached) * pin + self.cached * pcached
                + self.completion * pout) / 1e6


class NoMemSys:
    def __init__(self, embedder: bool, tmp: Path):
        from nomem import ApproxCounter, NoMem
        self._NoMem, self._Counter = NoMem, ApproxCounter
        self.kw = {"guard_memories": False}
        if embedder:
            from nomem.embed import Model2VecEmbedder
            self.kw["embedder"] = Model2VecEmbedder()
            self.kw["embedder"].encode(["warm up"])
        self.tmp = tmp
        self.paths: list[Path] = []

    def fresh(self, i: int):
        p = self.tmp / f"nomem{i}.db"
        self.paths.append(p)
        return self._NoMem(max_tokens=BUDGET, db=str(p), counter=self._Counter(),
                           session_id=f"s{i}", **self.kw)

    def add(self, m, text, ts, uid):
        return [m.add("user", text, timestamp=ts).id]

    def search(self, m, q, k, uid):
        return [{"id": h.id, "memory": h.content} for h in m.search(q, k)]

    def build_context(self, m, q):
        return m.build_context(q)

    def disk(self) -> int:
        return sum(_dir_bytes(f) for p in self.paths for f in p.parent.glob(p.name + "*"))


class Mem0Sys:
    def __init__(self, infer: bool, llm: str, tmp: Path):
        from mem0 import Memory
        from mem0_bench import _Embed
        self._Memory = Memory
        self.infer, self.llm = infer, llm
        self.embed = _Embed("potion")
        self.tmp = tmp
        self.usage = _Usage()
        if not infer:
            os.environ.setdefault("OPENAI_API_KEY", "unused-infer-off")

    def fresh(self, i: int):
        cfg = {
            "vector_store": {"provider": "qdrant", "config": {
                "collection_name": f"c{i}", "embedding_model_dims": self.embed.dims,
                "path": str(self.tmp / f"q{i}"), "on_disk": True}},
            "history_db_path": str(self.tmp / f"h{i}.db"),
            "embedder": {"provider": "openai", "config": {"embedding_dims": self.embed.dims}},
        }
        if self.infer:
            cfg["llm"] = {"provider": "openai", "config": {"model": self.llm, "temperature": 0}}
        m = self._Memory.from_config(cfg)
        m.embedding_model = self.embed
        if self.infer:
            self.usage.wrap(m.llm.client)
        return m

    def add(self, m, text, ts, uid):
        res = m.add([{"role": "user", "content": text}], user_id=uid,
                    metadata={"ts": ts}, infer=self.infer)
        return [r["id"] for r in res.get("results", []) if r.get("event") in ("ADD", "UPDATE")]

    def search(self, m, q, k, uid):
        res = m.search(q, top_k=k, filters={"user_id": uid}, threshold=0.0)
        return res["results"] if isinstance(res, dict) else res

    build_context = None

    def disk(self) -> int:
        return _dir_bytes(self.tmp)


def _pack(hits, counter):
    used, parts = 0, []
    for h in hits:
        t = counter.count(h["memory"]) + 1
        if used + t > BUDGET:
            continue
        parts.append(h)
        used += t
    return parts


def run_one(system: str, convs_spec: str, llm: str, turn_limit: int, q_limit: int) -> dict:
    logging.getLogger("mem0").setLevel(logging.ERROR)
    rss0 = _rss_mb()
    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix=f"perf-{system}-"))
    if system in ("nomem", "nomem-kw"):
        s = NoMemSys(system == "nomem", tmp)
    else:
        if system == "mem0-infer" and not os.environ.get("OPENAI_API_KEY"):
            sys.exit("mem0-infer needs OPENAI_API_KEY")
        s = Mem0Sys(system == "mem0-infer", llm, tmp)
    startup_s = time.perf_counter() - t0
    rss_start = _rss_mb()

    from nomem import ApproxCounter
    counter = ApproxCounter()
    data = json.loads(LOCOMO.read_text())
    convs = _parse_convs(convs_spec, len(data))
    add_lat, search_lat, pack_lat, ctx_lat = [], [], [], []
    turns = memories = questions = 0
    ctx_hit: list[float] = []
    cpu0 = time.process_time()
    llm_add_calls = 0
    for ci in convs:
        conv, uid = data[ci]["conversation"], f"conv{ci}"
        m = s.fresh(ci)
        origin: dict = {}
        n, done = 1, 0
        while f"session_{n}" in conv and not (turn_limit and done >= turn_limit):
            base = datetime.strptime(conv[f"session_{n}_date_time"].strip(),
                                     "%I:%M %p on %d %B, %Y").timestamp()
            for i, turn in enumerate(conv[f"session_{n}"]):
                if turn_limit and done >= turn_limit:
                    break
                t = time.perf_counter()
                ids = s.add(m, turn_text(turn), base + i * 30, uid)
                add_lat.append(time.perf_counter() - t)
                for mid in ids:
                    origin[mid] = turn["dia_id"]
                memories += len(ids)
                done += 1
            n += 1
        turns += done
        if isinstance(s, Mem0Sys):
            llm_add_calls = s.usage.calls
        print(f"  {system}: conv {ci} ingested {done} turns", file=sys.stderr, flush=True)
        qs = [q for q in data[ci]["qa"] if q.get("category") in CATEGORIES]
        if q_limit:
            qs = qs[:q_limit]
        seen = set(origin.values())
        for qa in qs:
            q = qa["question"]
            t = time.perf_counter()
            s.search(m, q, SEARCH_K, uid)
            search_lat.append(time.perf_counter() - t)
            t = time.perf_counter()
            parts = _pack(s.search(m, q, POOL, uid), counter)
            pack_lat.append(time.perf_counter() - t)
            if s.build_context is not None:
                t = time.perf_counter()
                s.build_context(m, q)
                ctx_lat.append(time.perf_counter() - t)
            ev = set(qa.get("evidence", [])) & seen
            if ev:
                got = {origin.get(h["id"]) for h in parts}
                ctx_hit.append(len(ev & got) / len(ev))
            questions += 1
    cpu_s = time.process_time() - cpu0
    rss_end = _rss_mb()
    disk = s.disk()
    out = {
        "system": system,
        "convs": convs,
        "turns": turns,
        "memories_stored": memories,
        "questions": questions,
        "startup_s": round(startup_s, 2),
        "latency": {"add": _stats(add_lat), "search_k10": _stats(search_lat),
                    "search_pack_1k": _stats(pack_lat)},
        "rss_mb": {"python_baseline": round(rss0, 1), "after_startup": round(rss_start, 1),
                   "after_ingest_and_queries": round(rss_end, 1), "peak": round(_peak_mb(), 1)},
        "disk_bytes": disk,
        "disk_bytes_per_turn": round(disk / max(turns, 1)),
        "cpu_s": round(cpu_s, 2),
        "packed_ctx_evidence_recall": round(100 * statistics.fmean(ctx_hit), 1) if ctx_hit else None,
    }
    if ctx_lat:
        out["latency"]["build_context_1k"] = _stats(ctx_lat)
    if isinstance(s, Mem0Sys) and s.infer:
        u = s.usage
        cost = u.cost(llm)
        out["llm"] = {
            "model": llm, "calls": u.calls, "calls_during_add": llm_add_calls,
            "prompt_tokens": u.prompt, "cached_prompt_tokens": u.cached,
            "completion_tokens": u.completion,
            "prompt_tokens_per_add": round(u.prompt / max(turns, 1)),
            "completion_tokens_per_add": round(u.completion / max(turns, 1)),
            "llm_call_latency": _stats(u.call_lat),
            "cost_usd": round(cost, 4) if cost is not None else None,
            "cost_usd_per_1k_adds": round(1000 * cost / max(turns, 1), 4) if cost is not None else None,
        }
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def _machine() -> dict:
    import psutil
    try:
        import mem0
        mem0_v = getattr(mem0, "__version__", None)
    except ImportError:
        mem0_v = None
    import nomem
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "processor": platform.processor() or platform.machine(),
            "nomem": getattr(nomem, "__version__", None), "mem0ai": mem0_v}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=["nomem", "nomem-kw", "mem0", "mem0-infer"])
    ap.add_argument("--all", action="store_true", help="run every system, each in its own process")
    ap.add_argument("--convs", default="0-9", help="LoCoMo conversation indices, e.g. 0-9 or 0,3")
    ap.add_argument("--infer-convs", default="0", help="--all: conversations for mem0-infer")
    ap.add_argument("--turn-limit", type=int, default=0, help="max turns ingested per conversation")
    ap.add_argument("--question-limit", type=int, default=0, help="max questions per conversation")
    ap.add_argument("--llm", default="gpt-4o-mini", help="OpenAI model for mem0-infer")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if not LOCOMO.exists():
        sys.exit(f"missing {LOCOMO}; see benchmarks/README.md")

    if not args.all:
        if not args.system:
            ap.error("--system or --all")
        res = run_one(args.system, args.convs, args.llm, args.turn_limit, args.question_limit)
        print(json.dumps(res, indent=2))
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(res, indent=2))
        return

    runs = []
    plan = [(sysname, args.convs) for sysname in ("nomem", "nomem-kw", "mem0")]
    plan += [(sysname, args.infer_convs) for sysname in ("nomem", "nomem-kw", "mem0")
             if args.infer_convs != args.convs]
    if os.environ.get("OPENAI_API_KEY"):
        plan.append(("mem0-infer", args.infer_convs))
    else:
        print("OPENAI_API_KEY not set: skipping mem0-infer", file=sys.stderr)
    with tempfile.TemporaryDirectory() as td:
        for i, (sysname, convs) in enumerate(plan):
            out = Path(td) / f"{i}.json"
            cmd = [sys.executable, __file__, "--system", sysname, "--convs", convs,
                   "--llm", args.llm, "--json", str(out)]
            if args.turn_limit:
                cmd += ["--turn-limit", str(args.turn_limit)]
            if args.question_limit:
                cmd += ["--question-limit", str(args.question_limit)]
            print(f"== {sysname} on conversations {convs}", file=sys.stderr, flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            runs.append(json.loads(out.read_text()))
    res = {"machine": _machine(), "budget_tokens": BUDGET, "search_k": SEARCH_K, "runs": runs}
    print(json.dumps(res, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
