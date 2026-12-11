"""Load and concurrency stress tests (run nightly: ``pytest -m stress``).

Many threads sharing one NoMem, many processes sharing one SQLite file, and
a busy MemoryService: no call may fail and no write may go missing from the
messages table, the keyword index or the annotations.
"""

import multiprocessing as mp
import threading
import warnings

import pytest

from nomem import MemoryService, NoMem

pytestmark = pytest.mark.stress

AUDIT = "https://claude.ai/artifact/DX1z3PMzymWjgBPtir7irM"


def _counts(conn, user_id=None):
    where, args = ("WHERE user_id = ?", (user_id,)) if user_id else ("", ())
    msgs = conn.execute(f"SELECT COUNT(*) FROM messages {where}", args).fetchone()[0]
    fts = conn.execute(f"SELECT COUNT(*) FROM messages_fts {where}", args).fetchone()[0]
    ann = conn.execute(f"SELECT COUNT(DISTINCT message_id) FROM annotations {where}",
                       args).fetchone()[0]
    return msgs, fts, ann


def _run_threads(n, target):
    errors: list[BaseException] = []

    def wrap(i):
        try:
            target(i)
        except BaseException as e:  # noqa: BLE001 - every failure counts
            errors.append(e)

    threads = [threading.Thread(target=wrap, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert not any(t.is_alive() for t in threads), "a thread hung"
    return errors


@pytest.mark.xfail(strict=False, reason=(
    "audit #1: one NoMem shared across threads raises IntegrityError / 'bad parameter "
    f"or other API misuse' and leaves messages out of the keyword index; {AUDIT}"))
def test_threads_sharing_one_nomem_lose_nothing(tmp_path):
    threads, per = 8, 200
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mem = NoMem(db=str(tmp_path / "mem.db"), max_tokens=500)

    def work(i):
        for j in range(per):
            mem.add("user", f"thread {i} note {j}: my sister moved to Berlin on Friday",
                    timestamp=1_750_000_000 + j)
            mem.build_context(query=f"thread {i} note {j} Berlin")

    errors = _run_threads(threads, work)
    assert not errors, f"{len(errors)} calls failed, first: {errors[0]!r}"
    assert _counts(mem.store.conn) == (threads * per,) * 3
    assert len(mem.search("thread 3 note 150", 50)) > 0


def test_memory_service_under_threads_loses_nothing(tmp_path):
    """The HTTP/MCP service locks around each call: many users at once are safe."""
    svc = MemoryService(str(tmp_path / "svc.db"), max_tokens=500)
    threads, per = 8, 100

    def work(i):
        for j in range(per):
            svc.add(f"user {i} turn {j}: I live in Paris and like coffee", user_id=f"u{i}")
            svc.context(f"turn {j} Paris", user_id=f"u{i}")
            svc.search("coffee", user_id=f"u{(i + 1) % threads}")

    errors = _run_threads(threads, work)
    assert not errors, f"{len(errors)} calls failed, first: {errors[0]!r}"
    conn = svc._mem("u0", "default").store.conn
    for i in range(threads):
        assert _counts(conn, f"u{i}") == (per,) * 3
    svc.close()


def _writer(path, i, per, q):
    import warnings as w
    w.simplefilter("ignore")
    errors = 0
    try:
        mem = NoMem(db=path, user_id=f"p{i}")
        for j in range(per):
            try:
                mem.add("user", f"process {i} write {j}: we met in Tokyo yesterday")
            except Exception:  # noqa: BLE001 - counted and reported by the parent
                errors += 1
        mem.close()
    except Exception:  # noqa: BLE001
        errors += per
    q.put(errors)


@pytest.mark.xfail(strict=False, reason=(
    "audit #6: the SQLite file uses the rollback journal with no busy_timeout, so "
    f"concurrent processes get 'database is locked' and lose writes; {AUDIT}"))
def test_processes_sharing_one_file_lose_no_writes(tmp_path):
    path = str(tmp_path / "shared.db")
    NoMem(db=path).close()  # create the schema once, before the race
    procs_n, per = 16, 300
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_writer, args=(path, i, per, q)) for i in range(procs_n)]
    for p in procs:
        p.start()
    errors = sum(q.get(timeout=600) for _ in procs)
    for p in procs:
        p.join(timeout=60)
    assert errors == 0, f"{errors} writes failed"
    mem = NoMem(db=path)
    assert _counts(mem.store.conn) == (procs_n * per,) * 3
