"""One NoMem shared across threads, and add() as one transaction."""

import threading

import pytest

from nomem import NoMem
from nomem.store import SQLiteStore
from nomem.tokens import ApproxCounter


_WORDS = ("apple river violin quartz meadow lantern copper falcon harbor pepper "
          "glacier saddle orchid tundra marble cobalt ember willow canyon parcel").split()


def _text(t: int, i: int) -> str:
    """Varied text, so the test exercises locking rather than near-duplicate rules."""
    w = _WORDS
    return f"note {t}-{i}: {w[(t * 7 + i) % 20]} {w[(i * 3 + 1) % 20]} {w[(t + i * 11) % 20]} on {i % 28 + 1} May"


def _hammer(mem: NoMem, n_threads: int, per_thread: int) -> list[BaseException]:
    errors: list[BaseException] = []
    start = threading.Barrier(n_threads)

    def work(t: int) -> None:
        start.wait()
        for i in range(per_thread):
            try:
                mem.add_user(_text(t, i))
                mem.build_context(f"what about {_WORDS[t]}?")
            except BaseException as e:  # noqa: BLE001 - collect everything
                errors.append(e)

    threads = [threading.Thread(target=work, args=(t,)) for t in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return errors


def test_shared_nomem_across_threads_loses_nothing(tmp_path):
    mem = NoMem(1000, db=str(tmp_path / "t.db"), counter=ApproxCounter())
    errors = _hammer(mem, n_threads=8, per_thread=200)
    assert errors == []
    st = mem.store
    n = st.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    assert n == 1600
    no_ann = st.conn.execute(
        "SELECT COUNT(*) FROM messages m LEFT JOIN annotations a ON a.message_id = m.id"
        " WHERE a.message_id IS NULL").fetchone()[0]
    assert no_ann == 0
    if st.fts_enabled:
        in_fts = st.conn.execute("SELECT COUNT(DISTINCT message_id) FROM messages_fts").fetchone()[0]
        assert in_fts == 1600
    mem.close()


def test_two_nomems_on_one_store_across_threads(tmp_path):
    store = SQLiteStore(str(tmp_path / "t.db"))
    a = NoMem(1000, db=store, session_id="a", counter=ApproxCounter())
    b = NoMem(1000, db=store, session_id="b", counter=ApproxCounter())
    errors: list[BaseException] = []

    def work(mem: NoMem) -> None:
        for i in range(150):
            try:
                mem.add_user(f"message {i} about my trip to Kyoto")
                mem.search("Kyoto trip")
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

    ts = [threading.Thread(target=work, args=(m,)) for m in (a, b, a, b)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    assert a.message_count() == 300 and b.message_count() == 300
    store.close()


def test_failed_add_rolls_back_everything(tmp_path, monkeypatch):
    mem = NoMem(1000, db=str(tmp_path / "t.db"), counter=ApproxCounter())
    mem.add_user("I live in Paris")
    st = mem.store
    tables = ["messages", "annotations", "entities", "times", "slots"]
    if st.fts_enabled:
        tables += ["messages_fts", "near_fts"]
    before = {t: st.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}

    def boom(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(mem.store, "add_annotation", boom)
    with pytest.raises(RuntimeError):
        mem.add_user("I moved to Berlin")
    monkeypatch.undo()
    after = {t: st.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
    assert after == before
    # The next add starts clean and is not swept into a half-done transaction.
    mem.add_user("I like tea")
    assert [h.message.content for h in mem.search_hits("tea")][0] == "I like tea"
    mem.close()
