"""Neighbour-aware indexing: a turn is also found through the words of the
turns just before and after it (``near_fts`` and neighbour-mixed vectors)."""
import sqlite3

import pytest

from nomem import NoMem, SQLiteStore
from nomem.embed import HashingEmbedder
from nomem.retrieval import RetrievalConfig


def _fts():
    try:
        sqlite3.connect(":memory:").execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        return True
    except sqlite3.OperationalError:
        return False


pytestmark = pytest.mark.skipif(not _fts(), reason="FTS5 not available")


def near_row(store, msg_id):
    r = store.conn.execute("SELECT content FROM near_fts WHERE rowid = ?", (msg_id,)).fetchone()
    return r[0] if r else None


def chat(mem):
    ids = []
    for text in ["Maria: How often do you work out with your family?",
                 "John: Three times a week; it keeps us on track.",
                 "Maria: Nice. I painted a sunset yesterday.",
                 "John: Cool, I went fishing on the lake.",
                 "Maria: My cat knocked over the paint."]:
        ids.append(mem.add("user", text).id)
    return ids


def test_a_short_reply_is_found_through_the_question_it_answers():
    mem = NoMem()
    ids = chat(mem)
    hits = mem.search_hits("How often does John work out with his family?", 3)
    assert ids[1] in [h.message.id for h in hits]
    reply = next(h for h in hits if h.message.id == ids[1])
    assert any(r.startswith("near#") for r in reply.reasons)


def test_a_direct_match_stays_above_the_turn_found_through_it():
    mem = NoMem()
    a = mem.add("user", "My dentist appointment got moved.")
    mem.add("user", "unrelated chatter about the weather")
    assert mem.search("when is the dentist appointment?", 2)[0].id == a.id


def test_neighbour_words_are_kept_current_as_turns_arrive():
    mem = NoMem()
    ids = chat(mem)
    assert "three times a week" in near_row(mem.store, ids[0])  # next turn, added later (indexed case-folded)
    assert "work out" in near_row(mem.store, ids[1]) and "sunset" in near_row(mem.store, ids[1])
    assert "sunset" not in (near_row(mem.store, ids[0]) or "")


def test_neighbours_never_cross_sessions():
    store = SQLiteStore()
    a = NoMem(db=store, session_id="s1").add("user", "alpha bravo")
    b = NoMem(db=store, session_id="s2").add("user", "charlie delta")
    assert near_row(store, a.id) is None and near_row(store, b.id) is None


def test_forget_removes_the_text_from_its_neighbours_rows():
    mem = NoMem()
    ids = chat(mem)
    mem.forget(ids[2])
    for i in (ids[1], ids[3]):
        assert "sunset" not in near_row(mem.store, i)
    assert "fishing" in near_row(mem.store, ids[1])  # the turns now next to each other


def test_erase_user_empties_near_rows():
    store = SQLiteStore()
    mem = NoMem(db=store, user_id="u1")
    chat(mem)
    NoMem(db=store, user_id="u2").add("user", "keep me")
    mem.erase_user()
    assert store.conn.execute("SELECT COUNT(*) FROM near_fts WHERE user_id = 'u1'").fetchone()[0] == 0


def test_an_older_store_is_backfilled_once_on_open(tmp_path):
    path = str(tmp_path / "old.db")
    mem = NoMem(db=path)
    ids = chat(mem)
    mem.store.conn.execute("DELETE FROM near_fts")
    mem.store.conn.execute("DELETE FROM nomem_meta WHERE key = 'near_fts'")
    mem.store.conn.commit()
    mem.close()
    store = SQLiteStore(path)
    assert "three times a week" in near_row(store, ids[0])
    flag = store.conn.execute("SELECT value FROM nomem_meta WHERE key = 'near_fts'").fetchone()
    assert flag is not None


def test_near_weight_zero_turns_it_off():
    weights = {**RetrievalConfig().weights, "near": 0}
    mem = NoMem(retrieval=RetrievalConfig(weights=weights))
    chat(mem)
    hits = mem.search_hits("How often does John work out with his family?", 5)
    assert not any(r.startswith("near#") for h in hits for r in h.reasons)


def test_previous_vector_is_re_embedded_with_its_new_neighbour():
    emb = HashingEmbedder(dim=64)
    mem = NoMem(embedder=emb)
    first = mem.add("user", "Maria: How often do you work out?")
    before = bytes(mem.store.conn.execute("SELECT vec FROM vectors WHERE message_id = ?", (first.id,)).fetchone()[0])
    mem.search("work out", 1)  # load the cached index
    mem.add("user", "John: Three times a week.")
    after = bytes(mem.store.conn.execute("SELECT vec FROM vectors WHERE message_id = ?", (first.id,)).fetchone()[0])
    assert before != after
    # The cached index was updated in place: each message once, no stale copy.
    hits = emb.similar(mem.store, "default", "default", "work out", 10)
    assert sorted(i for i, _ in hits) == [first.id, first.id + 1]
    index = emb.vector_index(mem.store, "default", "default")  # None without numpy
    assert index is None or sorted(index.ids.tolist()) == [first.id, first.id + 1]


def test_neighbour_weight_zero_keeps_plain_vectors():
    emb = HashingEmbedder(dim=64)
    emb.neighbour_weight = 0
    mem = NoMem(embedder=emb)
    first = mem.add("user", "alpha bravo")
    v1 = bytes(mem.store.conn.execute("SELECT vec FROM vectors WHERE message_id = ?", (first.id,)).fetchone()[0])
    mem.add("user", "charlie delta")
    v2 = bytes(mem.store.conn.execute("SELECT vec FROM vectors WHERE message_id = ?", (first.id,)).fetchone()[0])
    assert v1 == v2
