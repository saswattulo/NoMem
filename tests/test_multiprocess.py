"""Several processes writing one SQLite file must not lose writes."""

import multiprocessing as mp
import sqlite3

from nomem import NoMem
from nomem.tokens import ApproxCounter


def _writer(path: str, proc: int, n: int, out) -> None:
    errors = 0
    mem = NoMem(500, db=path, session_id=f"p{proc}", counter=ApproxCounter())
    for i in range(n):
        try:
            mem.add_user(f"process {proc} wrote note {i} about the harbor")
        except Exception:  # noqa: BLE001 - counted, not raised
            errors += 1
    mem.close()
    out.put(errors)


def _run(path: str, procs: int, n: int) -> int:
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    ps = [ctx.Process(target=_writer, args=(path, p, n, out)) for p in range(procs)]
    for p in ps:
        p.start()
    errors = sum(out.get(timeout=600) for _ in ps)
    for p in ps:
        p.join()
    return errors


def test_many_processes_lose_no_writes(tmp_path):
    path = str(tmp_path / "shared.db")
    NoMem(500, db=path, counter=ApproxCounter()).close()  # create the schema once
    procs, n = 16, 300
    errors = _run(path, procs, n)
    conn = sqlite3.connect(path)
    stored = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    indexed = conn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()[0]
    assert (errors, stored, indexed) == (0, procs * n, procs * n)


def test_file_store_uses_wal(tmp_path):
    mem = NoMem(500, db=str(tmp_path / "w.db"), counter=ApproxCounter())
    assert mem.store.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert mem.store.conn.execute("PRAGMA busy_timeout").fetchone()[0] >= 5000
