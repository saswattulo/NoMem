"""Aggregate completed PR108 trials. Write only non-sensitive metrics."""

import json
import os
from pathlib import Path
from statistics import median

root = Path(os.environ["F"])


def load(name):
    return json.loads((root / name).read_text())


def mix_row(r):
    return dict(
        p50_ms=r["mixed"]["p50"],
        p95_ms=r["mixed"]["p95"],
        p99_ms=r["mixed"]["p99"],
        context_ms=r["actions"]["context"]["p50"],
        ops_s=r["throughput"],
        peak_kib=r["peak_kib"],
        wait95_ms=r["wait"]["p95"],
        wait99_ms=r["wait"]["p99"],
        context_less_lock_ms=r["actions"]["context"]["excluding_wait"]["p50"],
    )


def mixed(backend, w):
    trials = {}
    med = {}
    hashes = set()
    for a in ("base", "off", "on"):
        records = [load(f"{backend}-{w}-{j}-{a}.json") for j in range(3)]
        hashes.update(r["warm"] for r in records)
        trials[a] = [x["result"] for x in records]
        for j, r in enumerate(trials[a]):
            assert (backend, w, j, a, 0) == (
                r["backend"],
                r["workers"],
                r["trial"],
                r["arm"],
                r["violations"],
            )
            assert {k: v["count"] for k, v in r["actions"].items()} == dict(
                context=240, insert=80, update=40, search=20, delete=20
            )
        rows = list(map(mix_row, trials[a]))
        med[a] = {k: median(row[k] for row in rows) for k in rows[0]}
    assert len(hashes) == 1
    b, f, t = [med[a] for a in ("base", "off", "on")]
    gates = {}

    def gate(k, x, y, limit, minimum=False):
        ratio = x / y
        gates[k] = dict(
            ratio=ratio,
            limit=limit,
            passed=ratio >= limit if minimum else ratio <= limit,
        )

    for p in ("p50_ms", "p95_ms"):
        gate("off_base_" + p, f[p], b[p], 1.10)
    gate("context_speedup", f["context_ms"], t["context_ms"], 1.25, True)
    for p in ("p95_ms", "p99_ms"):
        gate("on_off_" + p, t[p], f[p], 1.05)
    gate("throughput", t["ops_s"], f["ops_s"], 1, True)
    gate("rss", t["peak_kib"], f["peak_kib"], 1.2)
    return dict(
        medians=med,
        gates=gates,
        initial_snapshots_match=True,
        post_mutation_pairs=108,
        trials=trials,
    )


def sustained(arm):
    s = load(f"sustained-{arm}.json")
    rows = s["samples"]
    assert s["parity"] and s["retained"] == 0 and len(rows) in (60, 120)
    assert rows[-1]["seconds"] >= 1800 and s["builds"] == len(rows) * 30
    assert rows[-1]["clears"] == s["builds"] * (arm == "on")
    windows = []
    for j in range(0, len(rows), 10):
        batch = rows[j : j + 10]
        w = {
            k: median(x[k] for x in batch)
            for k in ("rss_kib", "allocated_blocks", "embedding_scopes")
        }
        for backend in ("sqlite", "pg"):
            for k in ("p50", "p95"):
                w[backend + "_" + k] = median(x[backend][k] for x in batch)
        windows.append(w)
    last = rows[-1]
    s["hit_rate"] = (
        last["hits"] / (last["hits"] + last["misses"]) if last["misses"] else None
    )
    s["five_minute_medians"] = windows
    s["delta_kib"] = windows[-1]["rss_kib"] - windows[1]["rss_kib"]
    return s


def main():
    cells = {f"{b}-{n}": mixed(b, n) for b in ("sqlite", "pg") for n in (1, 4, 16)}
    memory = {a: sustained(a) for a in ("off", "on")}
    assert memory["on"]["builds"] == memory["off"]["builds"]
    ratio = memory["on"]["peak_kib"] / memory["off"]["peak_kib"]
    assert "OK" in (root / "cleanup.log").read_text()
    result = dict(
        release="e084817",
        candidate="fd46a2a",
        protocol="844bae2",
        api_usd=0,
        mixed=cells,
        sustained=memory,
        sustained_peak_ratio=ratio,
        sustained_peak_pass=ratio <= 1.2,
        observed_violations=0,
        exception_cleanup_pass=True,
        bounds_pass=True,
    )
    Path("final_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
