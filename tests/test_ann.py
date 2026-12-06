"""Vector index: exact below the threshold, IVF above it, always current."""

import warnings

import pytest

np = pytest.importorskip("numpy")

from nomem import HashingEmbedder, IndexConfig, NoMem, VectorIndex  # noqa: E402


def _data(n=4000, dim=32, clusters=40, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, dim))
    x = centres[rng.integers(0, clusters, n)] + 0.3 * rng.normal(size=(n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


def _brute(x, ids, q, k):
    sims = x @ q
    top = np.argsort(-sims, kind="stable")[:k]
    return [int(ids[i]) for i in top]


def test_exact_matches_brute_force():
    x = _data(500)
    ids = np.arange(1000, 1500)
    idx = VectorIndex(32, IndexConfig(mode="exact"))
    idx.add(ids, x)
    for q in x[:20]:
        assert [i for i, _ in idx.search(q, 10)] == _brute(x, ids, q, 10)
    assert not idx.uses_ivf()


def test_ivf_recall_and_reordering_keep_ids():
    x = _data()
    ids = np.arange(len(x)) * 7 + 3  # ids unrelated to row numbers
    idx = VectorIndex(32, IndexConfig(mode="ivf"))
    idx.add(ids, x)
    rec = []
    for q in x[:100]:
        got = [i for i, _ in idx.search(q, 10)]
        rec.append(len(set(got) & set(_brute(x, ids, q, 10))) / 10)
        exact = idx.search(q, 10, exact=True)
        assert [i for i, _ in exact] == _brute(x, ids, q, 10)
    assert idx.uses_ivf() and idx.trains == 1
    assert np.mean(rec) > 0.9
    # Scores are real cosines of the right vectors after the in-place sort.
    by_id = dict(zip(ids.tolist(), x))
    for i, s in idx.search(x[5], 5):
        assert s == pytest.approx(float(by_id[i] @ x[5]), abs=1e-5)


def test_new_vectors_are_searchable_before_a_rebuild():
    x = _data(3000)
    idx = VectorIndex(32, IndexConfig(mode="ivf", rebuild_ratio=0.5))
    idx.add(np.arange(2000), x[:2000])
    idx.search(x[0], 5)
    builds = idx.builds
    idx.add([99_999], [x[2500]])  # lands in the tail
    assert idx.search(x[2500], 1)[0][0] == 99_999
    assert idx.builds == builds  # no rebuild for a small tail
    idx.add(np.arange(5000, 6000), x[2000:])  # tail > 50%: folded in on next query
    idx.search(x[0], 5)
    assert idx.builds == builds + 1 and idx._indexed == idx.n


def test_auto_threshold_and_validation():
    idx = VectorIndex(32, IndexConfig(threshold=1000))
    idx.add(np.arange(999), _data(999))
    assert not idx.uses_ivf()
    idx.add([5000], _data(1))
    assert idx.uses_ivf()
    with pytest.raises(ValueError):
        IndexConfig(mode="hnsw")
    with pytest.raises(ValueError):
        IndexConfig(nprobe=0)
    assert VectorIndex(8).search(np.ones(8), 3) == []


def test_k_larger_than_index_and_zero_vectors():
    idx = VectorIndex(4, IndexConfig(mode="exact"))
    idx.add([1, 2], [[0, 0, 0, 0], [1, 0, 0, 0]])
    assert [i for i, _ in idx.search([1, 0, 0, 0], 10)] == [2, 1]


def test_nomem_uses_ivf_and_stays_current():
    emb = HashingEmbedder(dim=64, index=IndexConfig(mode="ivf", threshold=0))
    mem = NoMem(embedder=emb, retrieval_top_k=5)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()
    for i in range(600):
        mem.add("user", f"{words[i % 12]} {words[(i * 5) % 12]} note number {i}")
    mem.search("anything", 3)  # loads + builds the index
    index = emb.vector_index(mem.store, "default", "default")
    assert index is not None and index.uses_ivf()
    planted = mem.add("user", "My grandmother's lasagne recipe uses nutmeg.")
    assert planted.id in [m.id for m in mem.search("lasagne nutmeg recipe", 5)]
    hits = emb.similar(mem.store, "default", "default", "grandmother lasagne nutmeg", 3)
    assert hits[0][0] == planted.id
    mem.forget(planted.id)
    assert planted.id not in [i for i, _ in emb.similar(mem.store, "default", "default",
                                                         "grandmother lasagne nutmeg", 3)]


def test_vectors_of_another_size_are_skipped_with_a_warning():
    from nomem import SQLiteStore

    store = SQLiteStore()
    NoMem(db=store, embedder=HashingEmbedder(dim=32)).add("user", "old embedder text")
    emb = HashingEmbedder(dim=64)
    emb.neighbour_weight = 0  # else the new embedder re-embeds the turn before
    mem = NoMem(db=store, embedder=emb)
    new = mem.add("user", "new embedder text")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        hits = emb.similar(store, "default", "default", "embedder text", 5)
    assert [i for i, _ in hits] == [new.id]
    assert any("not 64-dimensional" in str(x.message) for x in w)


def test_pure_python_fallback_without_numpy(monkeypatch):
    import nomem.embed as E

    monkeypatch.setattr(E, "_np", None)
    emb = HashingEmbedder(dim=64)
    mem = NoMem(embedder=emb)
    a = mem.add("user", "I keep bees on the roof")
    mem.add("user", "The train was late again")
    assert emb.similar(mem.store, "default", "default", "beekeeping bees roof", 1)[0][0] == a.id
    assert emb.vector_index(mem.store, "default", "default") is None


def test_session_keyword_search_uses_the_id_range_and_matches_the_filter():
    from nomem import SQLiteStore

    st = SQLiteStore()
    assert st.fts_rowid_is_id
    words = "coffee garden river train market dinner".split()
    for i in range(600):
        st.add_message("u", f"s{i % 7}", "user", f"{words[i % 6]} {words[(i * 5) % 6]} {i}", commit=False)
        st.add_message("v", f"s{i % 7}", "user", f"{words[i % 6]} other user {i}", commit=False)
    st.commit()
    st.delete_messages("u", [5, 9, 40])
    fast = [st.fts_scored("u", f"s{j}", "coffee river", 50) for j in range(7)]
    st.fts_rowid_is_id = False  # the filter-only path older stores use
    slow = [st.fts_scored("u", f"s{j}", "coffee river", 50) for j in range(7)]
    assert fast == slow and all(fast)
    assert st.fts_scored("u", "nope", "coffee", 5) == []
    assert not {5, 9, 40} & {i for lst in fast for i, _ in lst}


def test_legacy_store_keeps_the_filter_path(tmp_path):
    from nomem import SQLiteStore

    db = str(tmp_path / "old.db")
    st = SQLiteStore(db)
    st.conn.execute("DELETE FROM nomem_meta")  # as written before v0.4
    st.fts_rowid_is_id = False
    st.add_message("u", "s", "user", "first coffee")
    st.close()
    again = SQLiteStore(db)
    assert not again.fts_rowid_is_id
    again.add_message("u", "s", "user", "second coffee")
    assert len(again.fts_scored("u", "s", "coffee", 5)) == 2


def test_user_wide_keyword_search_same_with_or_without_the_shortcut():
    from nomem import SQLiteStore

    st = SQLiteStore()
    words = "coffee garden river train market dinner".split()
    for i in range(900):
        user = "big" if i % 10 else "small"
        st.add_message(user, f"s{i % 5}", "user", f"{words[i % 6]} {words[(i * 5) % 6]} {i}", commit=False)
    st.commit()
    for user in ("big", "small"):
        for k in (5, 50):
            fast = st.fts_scored(user, None, "coffee river", k)
            slow = [(int(r["id"]), -float(r["s"])) for r in st.conn.execute(
                "SELECT f.message_id AS id, bm25(messages_fts) AS s FROM messages_fts f "
                "WHERE messages_fts MATCH ? AND f.user_id = ? ORDER BY s LIMIT ?",
                ('"coffee" OR "river"', user, k))]
            assert sorted(s for _, s in fast) == sorted(s for _, s in slow)
            assert len(fast) == len(slow) == k
