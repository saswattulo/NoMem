"""Non-English and adversarial Unicode text (robustness research, item 1)."""

from nomem import NoMem
from nomem.store import SQLiteStore


def _keyword(mem, query, k=5):
    """Keyword (BM25) matches only, best first."""
    return mem.store.search(mem.user_id, mem.session_id, query, k)


def _old_store(path):
    """A store as written before the Unicode tokenizer: plain ``porter``, raw text."""
    mem = NoMem(db=path)
    mem.add("user", "मुझे क्रिकेट खेलना पसंद है")
    mem.add("user", "I live in Málaga now")
    c = mem.store.conn
    c.execute("DROP TABLE messages_fts")
    c.execute("CREATE VIRTUAL TABLE messages_fts USING fts5(content, message_id UNINDEXED,"
              " user_id UNINDEXED, session_id UNINDEXED, tokenize = 'porter')")
    c.execute("INSERT INTO messages_fts (content, message_id, user_id, session_id)"
              " SELECT content, id, user_id, session_id FROM messages")
    c.execute("DELETE FROM nomem_meta WHERE key = 'fts_rowid'")
    c.commit()
    mem.close()


def test_an_older_store_gets_the_unicode_tokenizer_on_open(tmp_path):
    path = str(tmp_path / "old.db")
    _old_store(path)
    store = SQLiteStore(path)
    sql = store.conn.execute("SELECT sql FROM sqlite_master WHERE name = 'messages_fts'").fetchone()[0]
    assert "categories" in sql
    assert store.fts_rowid_is_id
    mem = NoMem(db=store)
    assert [m.content for m in _keyword(mem, "क्रिकेट")] == ["मुझे क्रिकेट खेलना पसंद है"]
    assert [m.content for m in _keyword(mem, "Malaga")] == ["I live in Málaga now"]
    # opening again does not rebuild
    store.conn.execute("INSERT INTO messages_fts (rowid, content, message_id, user_id, session_id)"
                       " VALUES (999, 'marker', 999, 'x', 'y')")
    store.conn.commit()
    store.close()
    again = SQLiteStore(path)
    assert again.conn.execute("SELECT COUNT(*) FROM messages_fts WHERE rowid = 999").fetchone()[0] == 1


# ---------------------------------------------------------------------------
# The failures reproduced on 0.6.0 (robustness research, "Where it is weakest" 1)

FILLER = ["We went hiking on Saturday.", "The weather was lovely all week.",
          "I need to buy groceries tomorrow.", "My cat knocked over a plant."]


def _mem(*turns):
    mem = NoMem()
    for t in FILLER + list(turns):
        mem.add("user", t)
    return mem


def test_two_hindi_turns_are_not_collapsed_into_one():
    a, b = "मुझे क्रिकेट खेलना बहुत पसंद है", "कल मैंने अपने दोस्तों के साथ क्रिकेट देखा"
    mem = _mem(a, b)
    got = [m.content for m in mem.search("क्रिकेट", 5)]
    assert a in got and b in got


def test_two_japanese_turns_are_not_collapsed_and_match_a_short_query():
    a, b = "私は東京に住んでいます", "来月東京へ出張します"
    mem = _mem(a, b)
    got = [m.content for m in mem.search("東京", 5)]
    assert a in got and b in got


def test_emoji_only_turns_keep_their_own_keys():
    from nomem import annotate as A
    assert A.norm_hash("🎉🎉") != A.norm_hash("😢😢")
    assert A.hamming(A.simhash("🎉 congrats 🎉"), A.simhash("😢 sorry 😢")) > 3


def test_a_store_written_before_the_fix_does_not_collapse_on_the_old_empty_key():
    from nomem import annotate as A
    a, b = "मुझे क्रिकेट खेलना बहुत पसंद है", "कल मैंने अपने दोस्तों के साथ क्रिकेट देखा"
    mem = _mem(a, b)
    mem.store.conn.execute("UPDATE annotations SET norm_hash = ?, simhash = ? WHERE message_id > ?",
                           (A.EMPTY_HASH, A.EMPTY_SIMHASH, len(FILLER)))
    mem.store.conn.commit()
    got = [m.content for m in mem.search("क्रिकेट", 5)]
    assert a in got and b in got


def test_accented_names_are_whole_entities():
    from nomem import annotate as A
    assert A.entities("José vive en Málaga") == ["josé", "málaga"]
    mem = _mem("José vive en Málaga")
    assert mem.search("Málaga", 1)[0].content == "José vive en Málaga"
    assert mem.search("Malaga", 1)[0].content == "José vive en Málaga"


def test_zero_width_text_is_stored_as_written_but_indexed_clean():
    raw = "I live in Berl​in"
    mem = _mem(raw)
    assert [f["value"] for f in mem.facts() if f["attribute"] == "location"] == ["Berlin"]
    m = mem.search("Berlin", 1)[0]
    assert m.content == raw                       # display text untouched
    assert m.metadata.get("text_flags") == ["hidden-chars"]


def test_fullwidth_and_zero_width_queries_find_the_memory():
    mem = _mem("I keep my passwords in LastPass")
    for q in ("LastPass", "ＬａｓｔＰａｓｓ", "Last​Pass", "lastpass", "LASTPASS"):
        assert mem.search(q, 1)[0].content == "I keep my passwords in LastPass", q


def test_unicode_forms_of_a_query_return_the_same_results():
    import unicodedata
    mem = _mem("José moved to Málaga last spring", "Zoë bought a café near the Straße")
    for q in ("Málaga José", "café Zoë", "Straße"):
        want = [m.id for m in mem.search(q, 3)]
        for form in ("NFC", "NFD", "NFKC", "NFKD"):
            assert [m.id for m in mem.search(unicodedata.normalize(form, q), 3)] == want, (q, form)
        assert [m.id for m in mem.search(q.upper(), 3)] == want


def test_look_alike_letters_are_flagged_and_match_the_real_name():
    from nomem import annotate as A
    fake = "Send the money through PаyPal"     # Cyrillic а
    assert "paypal" in A.entities(fake)
    mem = _mem(fake)
    m = mem.search("PayPal", 1)[0]
    assert m.content == fake
    assert "mixed-script" in m.metadata["text_flags"]
