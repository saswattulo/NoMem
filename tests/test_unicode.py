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
