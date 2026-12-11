"""SQLite stores record their layout version and migrate step by step."""

import sqlite3

import pytest

from nomem import NoMem
from nomem import store as S
from nomem.store import SCHEMA_VERSION, SQLiteStore


def test_new_store_records_its_version(tmp_path):
    st = SQLiteStore(str(tmp_path / "a.db"))
    assert st.schema_version() == SCHEMA_VERSION
    st.close()


def test_unversioned_store_is_upgraded_and_keeps_its_data(tmp_path):
    path = str(tmp_path / "old.db")
    mem = NoMem(500, db=path)
    mem.add_user("I live in Lisbon")
    mem.close()
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA user_version = 0")  # as written by NoMem 0.6
    conn.commit()
    conn.close()
    mem = NoMem(500, db=path)
    assert mem.store.schema_version() == SCHEMA_VERSION
    assert mem.search("Lisbon")[0].content == "I live in Lisbon"
    mem.close()


def test_newer_store_is_refused(tmp_path):
    path = str(tmp_path / "new.db")
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="newer NoMem"):
        SQLiteStore(path)


def test_migration_steps_run_in_order_once(tmp_path, monkeypatch):
    path = str(tmp_path / "m.db")
    SQLiteStore(path).close()
    ran = []

    def add_column(st):
        ran.append(st.schema_version())
        st.conn.execute("ALTER TABLE messages ADD COLUMN source TEXT")

    monkeypatch.setattr(S, "SCHEMA_VERSION", SCHEMA_VERSION + 1)
    monkeypatch.setattr(S, "MIGRATIONS", S.MIGRATIONS + [add_column])
    st = SQLiteStore(path)
    assert ran == [SCHEMA_VERSION] and st.schema_version() == SCHEMA_VERSION + 1
    cols = [r[1] for r in st.conn.execute("PRAGMA table_info(messages)")]
    assert "source" in cols
    st.close()
    SQLiteStore(path).close()
    assert ran == [SCHEMA_VERSION]  # not run again


def test_failed_migration_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = str(tmp_path / "f.db")
    SQLiteStore(path).close()

    def broken(st):
        st.conn.execute("ALTER TABLE messages ADD COLUMN half TEXT")
        raise RuntimeError("step failed")

    monkeypatch.setattr(S, "SCHEMA_VERSION", SCHEMA_VERSION + 1)
    monkeypatch.setattr(S, "MIGRATIONS", S.MIGRATIONS + [broken])
    with pytest.raises(RuntimeError, match="step failed"):
        SQLiteStore(path)
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert "half" not in [r[1] for r in conn.execute("PRAGMA table_info(messages)")]
