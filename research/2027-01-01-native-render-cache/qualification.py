"""Offline PR108 workload. Use an empty private output directory per invocation."""

import hashlib
import json
import os
import random
import re
import resource
import sys
import tempfile
import time
import uuid
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median

from exact_documents import PIN, digest
from service_bench import counter_for

from nomem import Model2VecEmbedder
from nomem.service import MemoryService

out = Path(os.environ["F"])
clock = time.monotonic


def save(name, obj):
    tmp = out / (name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(out / name)


def model():
    path = Path(os.environ["POTION"])
    for f, h in PIN.items():
        if not f.startswith("finance-"):
            assert digest(path / f) == h
    return Model2VecEmbedder(str(path))


def service(stack, backend, arm, emb, c):
    if backend == "pg":
        import psycopg

        from nomem.pg_store import PostgresStore

        schema = "bench_" + uuid.uuid4().hex
        dsn = os.environ["NOMEM_TEST_POSTGRES"]

        def drop():
            with psycopg.connect(dsn, autocommit=True) as conn:
                conn.execute(f'DROP SCHEMA "{schema}" CASCADE')

        db = PostgresStore(dsn, schema=schema)
        stack.callback(drop)
        assert db.native_vector_search
    else:
        db = str(Path(stack.enter_context(tempfile.TemporaryDirectory())) / "bench.db")
    kw = {"cache_rendered_lines": True} if arm == "on" else {}
    s = MemoryService(
        db=db,
        counter=c,
        embedder=emb,
        scope="session",
        strict_budget=True,
        scrub=False,
        lock_timeout=120,
        retrieval_top_k=100,
        archival_ratio="auto",
        **kw,
    )
    stack.callback(s.close)
    return s


def scope(i):
    return dict(user_id=f"u{i // 2}", session_id=f"s{i % 2}")


def insert(s, i, n):
    text = f"Zone{i}X Item{n}Z project budget review " + (
        "quarterly cost schedule and project status. " * (1, 4, 12, 30)[n % 4]
    )
    return s.add(text, timestamp=1700000000 + n, **scope(i))["id"]


def read(s, i, n):
    return s.context(
        ("project budget", "quarterly cost", "project status")[n % 3],
        max_tokens=(1000, 2000, 4000)[n % 3],
        scope="session",
        explain=True,
        **scope(i),
    )


def check(c, i, res, old=()):
    if isinstance(res, dict):
        assert res["tokens_used"] <= res["max_tokens"]
        assert res["tokens_used"] == sum(
            c.count_message(m["role"], m["content"]) for m in res["messages"]
        )
        text = res["text"] + " " + str(res["messages"])
    else:
        text = str(res)
    assert all(int(x) == i for x in re.findall(r"Zone(\d+)X", text))
    assert not set(map(int, re.findall(r"Item(\d+)Z", text))).intersection(old)


def clean(s):
    assert all(getattr(m, "_render_memo", None) is None for m in s._mems.values())
    assert s.health()["lock"]["busy_errors"] == 0


def latency(ts):
    a = sorted(ts)
    return dict(
        p50=median(a), p95=a[(95 * len(a) - 1) // 100], p99=a[(99 * len(a) - 1) // 100]
    )


def rss():
    return (
        int(Path("/proc/self/statm").read_text().split()[1])
        * os.sysconf("SC_PAGE_SIZE")
        // 1024
    )


def observe():
    import nomem.core as core

    stats = Counter(hits=0, misses=0, evictions=0, max_entries=0, max_bytes=0, clears=0)
    live = weakref.WeakSet()

    class Probe(core.RenderMemo):
        def __init__(self):
            super().__init__()
            live.add(self)

        def get(self, key, render):
            before = len(self.items)
            hit = key in self.items
            value = super().get(key, render)
            count = len(self.items)
            stats["hits" if hit else "misses"] += 1
            stats["evictions"] += before + int(not hit and key in self.items) - count
            stats["max_entries"] = max(count, stats["max_entries"])
            stats["max_bytes"] = max(self.bytes, stats["max_bytes"])
            assert count <= 1024 and 0 <= self.bytes <= 1048576
            return value

        def clear(self):
            super().clear()
            assert not self.items and self.bytes == 0
            stats["clears"] += 1

    core.RenderMemo = Probe
    return stats, live


def rising(rows):
    x = [median(t["rss_kib"] for t in rows[j : j + 10]) for j in range(10, 60, 10)]
    return x[-1] - x[0] > 2048 or all(a < b for a, b in zip(x, x[1:]))


def sustain(arm, stack):
    c = counter_for("exact")
    emb = model()
    services = [service(stack, b, arm, emb, c) for b in ("sqlite", "pg")]
    for s in services:
        for i in range(2):
            for n in range(72):
                insert(s, i, i * 100 + n)
    stats, live = observe()
    rows = []
    hashes = hashlib.sha256()

    def sync(stage, data):
        save(stage + arm, data)
        other = out / (stage + ("on" if arm == "off" else "off"))
        deadline = clock() + 180
        while not other.exists():
            assert clock() < deadline
            time.sleep(0.1)
        return json.loads(other.read_text())

    sync("ready", True)
    start = clock()
    for j in range(120):
        times = [[], []]
        for k in range(j * 30, (j + 1) * 30):
            time.sleep(max(0, start + k - clock()))
            s = services[k % 2]
            i = k // 2 % 2
            t = clock()
            result = read(s, i, k)
            times[k % 2].append((clock() - t) * 1000)
            check(c, i, result)
            clean(s)
            assert not live
            hashes.update(json.dumps(result, sort_keys=True).encode())
        time.sleep(max(0, start + (j + 1) * 30 - clock()))
        rows.append(
            dict(
                seconds=round(clock() - start, 3),
                rss_kib=rss(),
                allocated_blocks=sys.getallocatedblocks(),
                embedding_scopes=len(getattr(emb, "_mats", {})),
                sqlite=latency(times[0]),
                pg=latency(times[1]),
                **stats,
            )
        )
        save("trace-" + arm + ".json", rows)
        if j == 59:
            more = rising(rows)
            other = sync("extend", more)
            if not (more or other):
                break
    assert stats["clears"] == len(rows) * 30 * (arm == "on")
    assert sync("match", hashes.hexdigest()) == hashes.hexdigest()
    save(
        "sustained-" + arm + ".json",
        dict(
            samples=rows,
            builds=len(rows) * 30,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            retained=0,
            parity=True,
        ),
    )


def mixed(backend, workers, arm, trial, stack):
    import threading

    from nomem import NoMem

    assert ("cache_rendered_lines" in NoMem.__init__.__code__.co_varnames) == (
        arm != "base"
    )
    c = counter_for("exact")
    s = service(stack, backend, arm, model(), c)
    ids = {}
    expected = [set() for _ in range(6)]
    targets = []
    for i, size in enumerate([64, 16, 24, 32, 40, 48]):
        for k in range(size):
            n = i * 100 + k
            ids[n] = insert(s, i, n)
            expected[i].add(n)
            if k < (30 if i == 0 else 6):
                targets.append((i, n))
    rng = random.Random(108)
    rng.shuffle(targets)
    jobs = []
    for index, kind in enumerate("u" * 40 + "d" * 20 + "a" * 80 + "r" * 240 + "s" * 20):
        if kind in "ud":
            i, n = targets[index]
            expected[i].remove(n)
        else:
            i = 0 if index % 2 == 0 else rng.randint(1, 5)
            n = None
        if kind in "ua":
            expected[i].add(1000 + index)
        jobs.append((index, kind, i, n))
    rng.shuffle(jobs)
    old = set()

    def probes(after):
        h = hashlib.sha256()
        for i in range(6):
            mem = s._mem(**scope(i))
            assert getattr(mem, "cache_rendered_lines", False) == (arm == "on")
            for n in range(3):
                res = read(s, i, n)
                check(c, i, res, old)
                h.update(json.dumps(res, sort_keys=True).encode())
                if after and arm != "base":
                    mem.cache_rendered_lines = arm != "on"
                    assert read(s, i, n) == res
                    mem.cache_rendered_lines = arm == "on"
        clean(s)
        return h.hexdigest()

    warm = probes(False)
    local = threading.local()
    acquire = s._acquire

    def timed_acquire(*args):
        t = clock()
        acquire(*args)
        local.wait += clock() - t

    s._acquire = timed_acquire

    def job(args):
        index, kind, i, n = args
        kw = scope(i)
        prior = old.copy()
        local.wait = 0
        start = clock()
        if kind == "r":
            res = read(s, i, index)
        elif kind == "s":
            res = s.search("project budget", scope="session", **kw)
        elif kind == "a":
            insert(s, i, 1000 + index)
        elif kind == "d":
            assert s.forget(ids[n], **kw)["deleted"] == 1
        else:
            with s.locked(kw["user_id"]):
                assert s.forget(ids[n], **kw)["deleted"] == 1
                insert(s, i, 1000 + index)
        ms = 1000 * (clock() - start)
        if kind in "ud":
            old.add(n)
        if kind in "rs":
            check(c, i, res, prior)
        return kind, ms, local.wait * 1000

    with ThreadPoolExecutor(max_workers=workers) as pool:
        t = clock()
        rows = list(pool.map(job, jobs))
        wall = clock() - t
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    s._acquire = acquire
    assert len(old) == 60
    for i in range(6):
        records = s.messages(limit=500, **scope(i))
        check(c, i, records, old)
        assert {
            int(re.search(r"Item(\d+)Z", r["content"])[1]) for r in records
        } == expected[i]
    for i, n in targets:
        check(c, i, s.search(f"Item{n}Z", scope="session", **scope(i)), old)
    probes(True)
    result = dict(
        backend=backend,
        workers=workers,
        trial=trial,
        arm=arm,
        peak_kib=peak,
        throughput=len(rows) / wall,
        wall_s=wall,
        violations=0,
        mixed=latency([x[1] for x in rows]),
        wait=latency([x[2] for x in rows]),
        actions={},
    )
    for a, name in zip("rauds", ("context", "insert", "update", "delete", "search")):
        sub = [(ms, w) for k, ms, w in rows if k == a]
        result["actions"][name] = dict(
            count=len(sub),
            **latency([x for x, _ in sub]),
            wait=latency([w for _, w in sub]),
            excluding_wait=latency([x - w for x, w in sub]),
        )
    save(f"{backend}-{workers}-{trial}-{arm}.json", dict(result=result, warm=warm))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    with ExitStack() as stack:
        if sys.argv[1] == "sustain":
            sustain(sys.argv[2], stack)
        else:
            mixed(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), stack)
