"""Cross-session recall: ``scope="user"`` searches every session of a user."""

import pytest

from nomem import MemoryService, NoMem
from nomem.embed import HashingEmbedder
from nomem.integrations import MemoryToolkit
from nomem.store import SQLiteStore

DAY = 86400.0
T0 = 1_700_000_000.0


def _two_sessions(**kwargs):
    store = SQLiteStore(":memory:")
    old = NoMem(user_id="u", session_id="trip", db=store, **kwargs)
    old.add_user("Our flight to Lisbon leaves from gate 42.", timestamp=T0)
    old.add_assistant("Noted, gate 42 for the Lisbon flight.", timestamp=T0 + 1)
    old.add_user("My sister Ana is joining us in Lisbon.", timestamp=T0 + 2)
    new = NoMem(user_id="u", session_id="today", db=store, **kwargs)
    new.add_user("Can you help me pack?", timestamp=T0 + 3 * DAY)
    return store, old, new


def test_default_scope_stays_in_session():
    _, _, new = _two_sessions()
    assert new.scope == "session"
    assert new.search("Lisbon flight gate") == []
    assert "gate 42" not in new.build_context("which gate is the Lisbon flight?").text


def test_user_scope_recalls_other_sessions():
    _, _, new = _two_sessions(scope="user")
    hits = new.search("Lisbon flight gate")
    assert hits and "gate 42" in hits[0].content
    assert hits[0].session_id == "trip"
    ctx = new.build_context("which gate is the Lisbon flight?")
    assert "gate 42" in ctx.text
    assert "other session] user: Our flight to Lisbon" in ctx.text
    # The recent window is still this session's own, never the other's.
    assert ctx.messages[-1] == {"role": "user", "content": "Can you help me pack?"}


def test_scope_override_per_call():
    _, old, new = _two_sessions()
    assert new.search("Lisbon flight gate", scope="user")
    assert "gate 42" in new.build_context("Lisbon gate?", scope="user").text
    # A memory from the caller's own session carries no "other session" tag.
    ctx = old.build_context("Lisbon gate?", scope="user")
    assert "other session" not in ctx.text
    with pytest.raises(ValueError):
        new.search("x", scope="everyone")
    with pytest.raises(ValueError):
        NoMem(scope="global")


def test_user_scope_never_reads_another_user():
    store, _, _ = _two_sessions()
    other = NoMem(user_id="someone-else", session_id="trip", db=store, scope="user")
    assert other.search("Lisbon flight gate") == []


def test_neighbours_stay_in_their_own_session():
    store = SQLiteStore(":memory:")
    a = NoMem(user_id="u", session_id="a", db=store)
    b = NoMem(user_id="u", session_id="b", db=store)
    a.add_user("The vault code is 7741.")
    b.add_user("Unrelated: I bought some tomatoes.")
    a.add_user("Remember the vault code for later.")
    hits = a.search_hits("vault code", k=10, scope="user")
    ids = {h.message.id for h in hits}
    tomato = [m for m in b.store.recent_messages("u", "b")][0].id
    assert tomato not in ids
    assert store.neighbors("u", None, [1], 1) == {1: [3]}


def test_entity_time_and_slot_rankers_cross_sessions():
    _, _, new = _two_sessions(scope="user")
    reasons = [r for h in new.search_hits("When is Ana coming?") for r in h.reasons]
    assert any(r.startswith("entity#") for r in reasons)
    assert new.sessions() == ["trip", "today"]


def test_vector_cache_sees_new_messages_in_every_view():
    emb = HashingEmbedder()
    store = SQLiteStore(":memory:")
    a = NoMem(user_id="u", session_id="a", db=store, embedder=emb, scope="user")
    b = NoMem(user_id="u", session_id="b", db=store, embedder=emb, scope="user")
    a.add_user("I keep my bicycle in the basement.")
    assert a.search("bicycle basement")  # warms the user-wide vector cache
    b.add_user("My kayak hangs in the garage.")
    hits = a.search_hits("kayak garage")
    assert hits and "kayak" in hits[0].message.content
    assert any(r.startswith("vector#") for r in hits[0].reasons)


def test_forget_works_across_sessions():
    _, _, new = _two_sessions(scope="user")
    hit = new.search("Lisbon flight gate")[0]
    assert new.forget(hit.id) == 1
    assert hit.id not in {m.id for m in new.search("Lisbon flight gate", k=10)}


def test_service_and_toolkit_scope():
    svc = MemoryService(":memory:")
    svc.add("I adopted a cat named Miso.", user_id="u", session_id="s1")
    assert svc.search("cat Miso", user_id="u", session_id="s2") == []
    hits = svc.search("cat Miso", user_id="u", session_id="s2", scope="user")
    assert hits and hits[0]["session_id"] == "s1"
    assert "Miso" in svc.context("cat's name?", user_id="u", session_id="s2", scope="user")["text"]

    wide = MemoryService(":memory:", scope="user")
    wide.add("I adopted a cat named Miso.", user_id="u", session_id="s1")
    assert wide.search("cat Miso", user_id="u", session_id="s2")

    tk = MemoryToolkit(svc, user_id="u", session_id="s2", scope="user")
    assert "Miso" in tk.recall("what is my cat called?")
    assert tk.search_memory("cat Miso")
    assert MemoryToolkit(svc, user_id="u", session_id="s2").search_memory("cat Miso") == []
    with pytest.raises(ValueError):
        MemoryToolkit(svc, scope="all")
