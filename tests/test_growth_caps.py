"""T10: a write key can't grow one user's pinned facts or conflict table
without limit (store.py enforces a per-user cap with eviction on both)."""

import nomem.store as S


def test_pinned_facts_are_capped_per_user(monkeypatch):
    monkeypatch.setattr(S, "MAX_PINNED_FACTS_PER_USER", 3)
    store = S.SQLiteStore(":memory:")
    for i in range(5):
        store.upsert_fact("alice", f"k{i}", f"v{i}")
    facts = store.get_facts("alice")
    assert len(facts) == 3
    # the oldest pins (k0, k1) were evicted; the newest three remain
    assert set(facts) == {"k2", "k3", "k4"}


def test_pinned_facts_cap_is_per_user_not_global(monkeypatch):
    monkeypatch.setattr(S, "MAX_PINNED_FACTS_PER_USER", 2)
    store = S.SQLiteStore(":memory:")
    for i in range(4):
        store.upsert_fact("alice", f"a{i}", "x")
    store.upsert_fact("bob", "note", "hi")
    assert len(store.get_facts("alice")) == 2
    assert store.get_facts("bob") == {"note": "hi"}


def test_overwriting_an_existing_pinned_fact_does_not_count_against_the_cap(monkeypatch):
    monkeypatch.setattr(S, "MAX_PINNED_FACTS_PER_USER", 2)
    store = S.SQLiteStore(":memory:")
    store.upsert_fact("alice", "note", "first")
    store.upsert_fact("alice", "other", "x")
    for _ in range(5):
        store.upsert_fact("alice", "note", "updated again")  # same key, repeated overwrite
    facts = store.get_facts("alice")
    assert len(facts) == 2
    assert facts["note"] == "updated again"


def test_conflicts_are_capped_per_user(monkeypatch):
    monkeypatch.setattr(S, "MAX_CONFLICTS_PER_USER", 3)
    store = S.SQLiteStore(":memory:")
    for i in range(5):
        store.add_conflict("alice", older_id=i * 2 + 1, newer_id=i * 2 + 2,
                            kind="slot", detail=f"conflict {i}", confidence=0.5 + i * 0.01)
    rows = store.conflicts("alice")
    assert len(rows) == 3
    # the lowest-confidence rows were evicted; the highest-confidence ones remain
    assert {r["detail"] for r in rows} == {"conflict 2", "conflict 3", "conflict 4"}


def test_conflicts_cap_is_per_user_not_global(monkeypatch):
    monkeypatch.setattr(S, "MAX_CONFLICTS_PER_USER", 1)
    store = S.SQLiteStore(":memory:")
    store.add_conflict("alice", 1, 2, kind="slot", detail="a1", confidence=0.6)
    store.add_conflict("alice", 3, 4, kind="slot", detail="a2", confidence=0.9)
    store.add_conflict("bob", 5, 6, kind="slot", detail="b1", confidence=0.6)
    assert len(store.conflicts("alice")) == 1
    assert store.conflicts("alice")[0]["detail"] == "a2"
    assert len(store.conflicts("bob")) == 1
