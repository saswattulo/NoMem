"""PostgresStore: the same answers as SQLiteStore, from Postgres.

Runs only when ``NOMEM_TEST_POSTGRES`` names a database NoMem may write to
(each test uses its own schema and drops it after), e.g.::

    NOMEM_TEST_POSTGRES=postgresql://postgres@localhost:5432/postgres pytest tests/test_postgres.py

pgvector is used when the server has it; ``test_without_pgvector`` covers
the fallback either way.
"""

import os
import random
import uuid

import pytest

DSN = os.environ.get("NOMEM_TEST_POSTGRES")
pytestmark = pytest.mark.skipif(not DSN, reason="set NOMEM_TEST_POSTGRES to run the Postgres tests")

from nomem import MemoryService, NoMem  # noqa: E402
from nomem.embed import HashingEmbedder  # noqa: E402
from nomem.store import SQLiteStore, open_store  # noqa: E402
from nomem.tokens import ApproxCounter  # noqa: E402

T0 = 1_700_000_000

NAMES = ["Rex", "Lisbon", "Munich", "Berlin", "Priya", "Tokyo", "Marco", "Oslo"]
TEMPLATES = [
    "I adopted a dog named {n} last week.",
    "My sister {n} lives in {m} now.",
    "I work as a nurse at the city hospital in {m}.",
    "Three times a week!",
    "How often do you go swimming with {n}?",
    "Yesterday I ran 10k in the park near {m}.",
    "I moved to {m} in 2021.",
    "Actually I now live in {m}.",
    "My favourite food is sushi, {n} prefers ramen.",
    "We are flying to {m} next Friday at 9am.",
    "The flight to {m} is now at 11am instead.",
    "{n} said the concert on 4 May 2023 was amazing.",
    "Can you recommend a hotel in {m}?",
    "I'd suggest the Grand Hotel {m}, it's close to the old town.",
    "My budget is 200 euros per night.",
]
QUERIES = [
    "what's my dog called", "where does my sister live", "how often swimming", "where do I live",
    "job hospital", "what time is the flight", "concert May 2023", "which hotel did you recommend",
    "favourite food", "when did I move", "the the the", "budget per night", "Priya Tokyo",
]


def _schema() -> str:
    return "t_" + uuid.uuid4().hex[:12]


@pytest.fixture
def pg():
    from nomem.pg_store import PostgresStore

    stores = []

    def make(**kw):
        s = PostgresStore(DSN, schema=kw.pop("schema", None) or _schema(), **kw)
        stores.append(s)
        return s

    yield make
    import psycopg

    for s in stores:
        s.close()
    with psycopg.connect(DSN, autocommit=True) as c:
        for schema in {s.schema for s in stores}:
            c.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def _conversation(seed: int = 7, n: int = 160) -> list[tuple[str, str, str, str, float]]:
    """``(user, session, role, text, timestamp)`` for two users over several sessions."""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        user = "alice" if i % 5 else "bob"
        session = f"s{i // 40}"
        text = rnd.choice(TEMPLATES).format(n=rnd.choice(NAMES), m=rnd.choice(NAMES))
        role = "assistant" if "suggest" in text or "Three" in text else "user"
        out.append((user, session, role, text, T0 + i * 3600 * 7))
    return out


def _fill(store, embedder=None) -> dict:
    mems: dict = {}
    for user, session, role, text, ts in _conversation():
        key = (user, session)
        if key not in mems:
            mems[key] = NoMem(1000, user_id=user, session_id=session, db=store,
                              counter=ApproxCounter(), embedder=embedder)
        mems[key].add(role, text, timestamp=ts, metadata={"turn": len(text) % 3, "who": {"name": user}})
    mems[("alice", "s1")].remember("passport", "XQ7781234")
    return mems


def _answers(mems: dict) -> list:
    out = []
    for (user, session), mem in sorted(mems.items()):
        for q in QUERIES:
            out.append([(m.id, m.content) for m in mem.search(q, 8)])
            out.append([(m.id, m.content) for m in mem.search(q, 8, scope="user")])
        out.append(mem.build_context(query=QUERIES[0]).text)
        out.append(mem.build_context(query=QUERIES[5], scope="user").text)
    return out


@pytest.mark.parametrize("embedder", [None, "hashing"])
def test_same_answers_as_sqlite(pg, embedder):
    lite = _fill(SQLiteStore(), HashingEmbedder() if embedder else None)
    post = _fill(pg(), HashingEmbedder() if embedder else None)
    assert _answers(post) == _answers(lite)


def test_store_methods_match_sqlite(pg):
    a, b = SQLiteStore(), pg()
    _fill(a)
    _fill(b)
    ids = list(range(1, 60))
    for name, args in [
        ("fts_scored", ("alice", None, "dog Rex hospital", 20)),
        ("fts_scored", ("alice", "s1", "flight Munich", 20)),
        ("near_scored", ("alice", None, "swimming", 20)),
        ("entity_ranked", ("alice", None, ["Rex", "Lisbon"], 20)),
        ("time_ranked", ("alice", "s0", [(T0, T0 + 10 * 86400)], 20)),
        ("neighbors", ("alice", None, [3, 9, 40])),
        ("in_session", ("alice", "s0", ids)),
        ("timed_ids", (ids,)),
        ("in_time_ranges", (ids, [(T0, T0 + 3 * 86400)])),
        ("count_messages", ("alice", None)),
        ("session_ids", ("alice",)),
        ("message_ids", ("bob", "s2")),
        ("user_ids", ("al",)),
        ("get_facts", ("alice",)),
        ("current_slots", ("alice",)),
        ("slot_history", ("alice",)),
        ("conflicts", ("alice",)),
        ("count_vectors", ("alice", None)),
    ]:
        x, y = getattr(a, name)(*args), getattr(b, name)(*args)
        if name.endswith("_scored"):
            x, y = [(i, round(s, 9)) for i, s in x], [(i, round(s, 9)) for i, s in y]
        assert x == y, name
    assert a.annotations(ids) == b.annotations(ids)
    assert a.get_messages(ids) == b.get_messages(ids)
    for key, value in [("turn", "1"), ("turn", None), ("who.name", "alice"), ("missing", None)]:
        assert a.messages_with_meta("alice", "s1", key, value) == b.messages_with_meta("alice", "s1", key, value)
    assert a.near_contents(12) == b.near_contents(12)


def test_forget_and_erase(pg):
    lite, post = _fill(SQLiteStore()), _fill(pg())
    for mems in (lite, post):
        mem = mems[("alice", "s1")]
        mem.forget(mem.store.message_ids("alice", "s1")[:10])
    assert _answers(post) == _answers(lite)
    store = post[("alice", "s0")].store
    gone = post[("alice", "s0")].erase_user()
    want = lite[("alice", "s0")].erase_user()
    assert gone == want and gone["messages"] > 0
    for table in ("messages", "annotations", "entities", "times", "slots", "vectors", "frames",
                  "conflicts", "facts", "fts_terms", "fts_docs"):
        n = store.conn.execute(f"SELECT count(*) AS n FROM {table} WHERE user_id = %s", ("alice",)).fetchone()["n"]
        assert n == 0, table
    assert post[("alice", "s1")].search("dog", 5) == []
    assert post[("bob", "s0")].search("dog", 5, scope="user")
    # BM25 statistics follow the deletions: bob's scores match a store that never had alice.
    fresh = SQLiteStore()
    for user, session, role, text, ts in _conversation():
        if user == "bob":
            NoMem(user_id=user, session_id=session, db=fresh, counter=ApproxCounter()).add(role, text, timestamp=ts)
    got = [round(s, 6) for _, s in store.fts_scored("bob", None, "dog hotel Munich", 50)]
    assert got == [round(s, 6) for _, s in fresh.fts_scored("bob", None, "dog hotel Munich", 50)]


def test_without_pgvector(pg):
    lite = _fill(SQLiteStore(), HashingEmbedder())
    store = pg(vector=False)
    assert not store.pgvector and not store.native_vector_search
    post = _fill(store, HashingEmbedder())
    assert _answers(post) == _answers(lite)


def test_vectors_round_trip_and_skip_other_sizes(pg):
    store = pg()
    if not store.pgvector:
        pytest.skip("server has no pgvector")
    emb = HashingEmbedder(dim=64)
    mem = NoMem(db=store, embedder=emb, counter=ApproxCounter())
    mem.add_user("I adopted a dog named Rex.")
    mem.add_user("My sister lives in Lisbon.")
    (mid, blob), _ = store.vectors("default", "default")
    assert len(blob) == 4 * 64
    NoMem(db=store, embedder=HashingEmbedder(dim=32), session_id="other",
          counter=ApproxCounter()).add_user("A dog called Rex too.")
    hits = emb.similar(store, "default", None, "dog Rex", 5)
    assert [i for i, _ in hits][:1] == [1] and all(i != 3 for i, _ in hits)


def test_two_connections_share_one_store(pg):
    schema = _schema()
    a, b = pg(schema=schema), pg(schema=schema)
    NoMem(db=a, user_id="u", counter=ApproxCounter()).add_user("I live in Quuxville.")
    assert [m.content for m in NoMem(db=b, user_id="u", counter=ApproxCounter()).search("Quuxville")] \
        == ["I live in Quuxville."]


def test_urls_open_postgres():
    import psycopg

    from nomem.pg_store import PostgresStore

    store = open_store(DSN)
    try:
        assert isinstance(store, PostgresStore) and store.schema == "nomem"
        svc = MemoryService(DSN)
        svc.add("I live in Quuxville.", user_id="pg-url-test")
        assert svc.search("Quuxville", user_id="pg-url-test")
        svc.erase_user("pg-url-test")
        svc.close()
    finally:
        store.close()
        with psycopg.connect(DSN, autocommit=True) as c:
            c.execute('DROP SCHEMA IF EXISTS "nomem" CASCADE')


def test_bad_schema_name_is_refused():
    from nomem.pg_store import PostgresStore

    with pytest.raises(ValueError):
        PostgresStore(DSN, schema='x"; DROP TABLE y; --')


def test_tenant_keys_are_isolated_on_postgres(pg):
    from nomem.auth import ApiKey

    svc = MemoryService(pg())
    acme, globex = ApiKey("a", "acme", "alice"), ApiKey("g", "globex")
    svc.add("My bank PIN is 4921.", user_id=acme.store_user(None, write=True))
    svc.add("I like tea.", user_id=globex.store_user("alice", write=True))
    assert [h["content"] for h in svc.search("bank PIN", user_id=globex.store_user("alice"))] != [
        "My bank PIN is 4921."]
    assert "4921" not in svc.context("bank PIN", user_id=globex.store_user("alice"))["text"]
    svc.erase_user(globex.store_user("alice", write=True))
    assert [h["content"] for h in svc.search("bank PIN", user_id=acme.store_user(None))] == [
        "My bank PIN is 4921."]


def test_pinned_facts_are_capped_per_user_on_postgres(pg, monkeypatch):
    import nomem.pg_store as PG

    monkeypatch.setattr(PG, "MAX_PINNED_FACTS_PER_USER", 3)
    store = pg()
    for i in range(5):
        store.upsert_fact("alice", f"k{i}", f"v{i}")
    facts = store.get_facts("alice")
    assert len(facts) == 3
    assert set(facts) == {"k2", "k3", "k4"}


def test_conflicts_are_capped_per_user_on_postgres(pg, monkeypatch):
    import nomem.pg_store as PG

    monkeypatch.setattr(PG, "MAX_CONFLICTS_PER_USER", 3)
    store = pg()
    for i in range(5):
        store.add_conflict("alice", older_id=i * 2 + 1, newer_id=i * 2 + 2,
                            kind="slot", detail=f"conflict {i}", confidence=0.5 + i * 0.01)
    rows = store.conflicts("alice")
    assert len(rows) == 3
    assert {r["detail"] for r in rows} == {"conflict 2", "conflict 3", "conflict 4"}
