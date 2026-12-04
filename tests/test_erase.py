"""erase_user() and scrubbing: a user's text must not survive in the SQLite file."""

from pathlib import Path

import pytest

from nomem import MemoryService, NoMem
from nomem.store import SQLiteStore

SECRETS = [b"zorblaxite", b"Quuxville", b"quuxvil", b"XQ7781234", b"alice-7f3"]


def _fill(path, secure=True):
    """Two users in one file. With ``secure=False`` the store behaves like 0.4.0 and earlier."""
    store = SQLiteStore(str(path))
    if not secure:
        store.conn.execute("PRAGMA secure_delete = OFF")
    alice = NoMem(user_id="alice-7f3", db=store)
    trip = NoMem(user_id="alice-7f3", session_id="trip", db=store)
    bob = NoMem(user_id="bob", db=store)
    for i in range(200):
        alice.add_user(f"My codeword is zorblaxite number {i} and I live in Quuxville.",
                       timestamp=1_700_000_000 + i)
        bob.add_user(f"Bob talks about gardening and tomatoes, day {i}.", timestamp=1_700_000_000 + i)
        if i % 50 == 0:
            trip.add_user(f"Tomorrow I'm going to Quuxville for {i} days.")
    alice.remember("passport", "XQ7781234")
    alice.build_context(query="where do I live?")
    return store, alice, bob


def _file_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    for extra in (Path(str(path) + "-wal"), Path(str(path) + "-journal")):
        if extra.exists():
            data += extra.read_bytes()
    return data


def _assert_gone(path: Path):
    data = _file_bytes(path)
    left = {s.decode(): data.count(s) for s in SECRETS if s in data}
    assert not left, f"erased text still in the file: {left}"
    assert b"gardening" in data  # the other user's memories stay


@pytest.mark.parametrize("secure", [True, False], ids=["new-store", "pre-0.5-store"])
def test_erase_user_leaves_no_trace_in_the_file(tmp_path, secure):
    path = tmp_path / "mem.db"
    store, alice, bob = _fill(path, secure)
    gone = alice.erase_user()
    assert gone["messages"] == 204 and gone["facts"] == 1
    for table in SQLiteStore._USER_TABLES + ("messages_fts",):
        assert store.conn.execute(f"SELECT COUNT(*) FROM {table} WHERE user_id = ?",
                                  ("alice-7f3",)).fetchone()[0] == 0, table
    _assert_gone(path)
    assert alice.log == []  # the last context's decision log quoted the erased text
    assert alice.search("codeword zorblaxite") == []
    assert "Quuxville" not in alice.build_context(query="where do I live?").text
    assert "tomatoes" in bob.search("tomatoes gardening", 1)[0].content


def test_erase_user_in_wal_mode(tmp_path):
    path = tmp_path / "mem.db"
    store = SQLiteStore(str(path))
    store.conn.execute("PRAGMA journal_mode = WAL")
    alice = NoMem(user_id="alice-7f3", db=store)
    bob = NoMem(user_id="bob", db=store)
    for i in range(100):
        alice.add_user(f"zorblaxite {i}, Quuxville, passport XQ7781234")
        bob.add_user(f"gardening {i}")
    alice.erase_user()
    _assert_gone(path)


def test_plain_forget_zeroes_text_and_scrub_removes_index_terms(tmp_path):
    path = tmp_path / "mem.db"
    store, alice, _ = _fill(path)
    ids = store.message_ids("alice-7f3", "default")
    alice.forget(ids)
    data = _file_bytes(path)
    assert b"zorblaxite number" not in data  # the message text itself is zeroed
    trip = NoMem(user_id="alice-7f3", session_id="trip", db=store)
    trip.forget_session(scrub=True)
    alice.store.conn.execute("DELETE FROM facts WHERE user_id = ?", ("alice-7f3",))
    alice.store.conn.commit()
    alice.store.scrub()
    _assert_gone(path)


def test_service_erase_user_drops_cached_sessions(tmp_path):
    svc = MemoryService(str(tmp_path / "mem.db"))
    svc.add("I live in Quuxville.", user_id="alice-7f3", session_id="a")
    svc.add("My passport is XQ7781234.", user_id="alice-7f3", session_id="b")
    svc.remember("passport", "XQ7781234", user_id="alice-7f3")
    svc.add("I like gardening.", user_id="bob")
    out = svc.erase_user("alice-7f3")
    assert out["deleted"]["messages"] == 2 and out["deleted"]["facts"] == 1
    assert not any(k[0] == "alice-7f3" for k in svc._mems)
    ctx = svc.context("where do I live?", user_id="alice-7f3", session_id="a", scope="user")
    assert "Quuxville" not in ctx["text"]
    assert svc.search("gardening", user_id="bob")
    with pytest.raises(ValueError):
        svc.erase_user("")


def test_erase_user_on_an_in_memory_store():
    mem = NoMem(user_id="u")
    mem.add_user("I live in Quuxville.")
    assert mem.erase_user()["messages"] == 1
    assert mem.erase_user() == {}
    assert mem.search("Quuxville") == []
