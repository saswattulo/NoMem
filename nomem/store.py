"""SQLite persistence for the three memory tiers.

Local-first by design: everything lives in one SQLite file (or ``:memory:``),
with no external services and no extra dependencies. Full-text retrieval uses
SQLite's built-in FTS5, so the archival tier works with zero embedding models.

Scoping is ``user_id`` + ``session_id``:
- messages / summaries are session-scoped (a conversation),
- facts are user-scoped (durable, span sessions).

Read methods that take a ``session_id`` accept ``None`` for "every session of
this user" (cross-session recall). Writes always name one session.
"""

from __future__ import annotations

import functools
import inspect
import json
import re
import sqlite3
import threading
import time
from typing import Optional

from . import textnorm as T
from .models import Message

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    session_id TEXT NOT NULL,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    tokens     INTEGER,
    created_at REAL NOT NULL,
    metadata   TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_scope ON messages(user_id, session_id, id);

CREATE TABLE IF NOT EXISTS summaries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    content     TEXT NOT NULL,
    covers_from INTEGER,
    covers_to   INTEGER,
    tokens      INTEGER,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_summaries_scope ON summaries(user_id, session_id, id);

CREATE TABLE IF NOT EXISTS annotations (
    message_id INTEGER PRIMARY KEY,
    user_id    TEXT NOT NULL,
    session_id TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0,
    norm_hash  TEXT,
    simhash    INTEGER,
    keyphrases TEXT
);
CREATE INDEX IF NOT EXISTS idx_ann_hash ON annotations(user_id, session_id, norm_hash);

CREATE TABLE IF NOT EXISTS entities (
    message_id INTEGER NOT NULL,
    user_id    TEXT NOT NULL,
    session_id TEXT NOT NULL,
    entity     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entities ON entities(user_id, session_id, entity);
CREATE INDEX IF NOT EXISTS idx_entities_user ON entities(user_id, entity);  -- scope="user"

CREATE TABLE IF NOT EXISTS times (
    message_id INTEGER NOT NULL,
    user_id    TEXT NOT NULL,
    session_id TEXT NOT NULL,
    t_start    REAL NOT NULL,
    t_end      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_times ON times(user_id, session_id, t_start);
CREATE INDEX IF NOT EXISTS idx_times_user ON times(user_id, t_start);
CREATE INDEX IF NOT EXISTS idx_messages_time ON messages(user_id, created_at);

CREATE TABLE IF NOT EXISTS slots (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           TEXT NOT NULL,
    subject           TEXT NOT NULL,
    attribute         TEXT NOT NULL,
    value             TEXT NOT NULL,
    multi             INTEGER NOT NULL DEFAULT 0,
    valid_from        REAL NOT NULL,
    valid_to          REAL,
    source_message_id INTEGER,
    closed_by         INTEGER
);
CREATE INDEX IF NOT EXISTS idx_slots ON slots(user_id, subject, attribute, valid_to);

CREATE TABLE IF NOT EXISTS vectors (
    message_id INTEGER PRIMARY KEY,
    user_id    TEXT NOT NULL,
    session_id TEXT NOT NULL,
    vec        BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vectors ON vectors(user_id, session_id);

CREATE TABLE IF NOT EXISTS frames (
    user_id    TEXT NOT NULL,
    session_id TEXT NOT NULL,
    frame_hash TEXT NOT NULL,
    message_id INTEGER NOT NULL,
    speaker    TEXT NOT NULL,
    sentence   TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_frames ON frames(user_id, frame_hash, speaker);

CREATE TABLE IF NOT EXISTS conflicts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    older_id   INTEGER NOT NULL,
    newer_id   INTEGER NOT NULL,
    kind       TEXT NOT NULL,
    attribute  TEXT,
    detail     TEXT NOT NULL,
    confidence REAL NOT NULL,
    UNIQUE(older_id, newer_id)
);
CREATE INDEX IF NOT EXISTS idx_conflicts_older ON conflicts(user_id, older_id);
CREATE INDEX IF NOT EXISTS idx_conflicts_newer ON conflicts(user_id, newer_id);

CREATE TABLE IF NOT EXISTS facts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(user_id, key)
);
"""

# Keyword tables index ``textnorm.index_text`` of each message (NFKC, case
# folded, invisible characters removed, unspaced scripts as character pairs),
# never the displayed text. ``unicode61`` with combining marks as token
# characters keeps Hindi words whole (by default FTS5 splits them at every
# vowel sign) and ``remove_diacritics 2`` matches "Malaga" to "Málaga".
# SQLite builds older than 3.27 lack these options and get plain ``porter``.
TOKENIZER = "porter unicode61 remove_diacritics 2 categories ''L* N* Co M*''"
_OLD_TOKENIZER = "porter"
_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    message_id UNINDEXED,
    user_id    UNINDEXED,
    session_id UNINDEXED,
    tokenize = '{tok}'
);
"""

# Words of each message's neighbours (the turn before and after it in its
# session), searchable apart from its own words. A short reply ("Three times
# a week!") often shares no word with a question about it; the question's
# words are in the turn it answers. Rowid = message id. Each row is derived
# from ``messages`` (see ``SQLiteStore._near_text``), so it can be rebuilt.
_NEAR_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS near_fts USING fts5(
    content,
    user_id    UNINDEXED,
    session_id UNINDEXED,
    tokenize = '{tok}'
);
"""
# Only short exchanges link: a turn and a neighbour each at most NEAR_CHARS
# long. A long answer or a pasted document is about itself; mixing it into
# the turns around it (or them into it) blurs both (LongMemEval, step 14).
NEAR_CHARS = 400

# A write key can call remember()/pin a fact, or flood contradiction
# detection, as often as it likes: bound how much of either one user can
# accumulate, so a compromised or careless write key can grow neither table
# without limit. Pinning past the cap evicts the least recently updated
# fact; a new conflict past the cap evicts the lowest-confidence one.
# Comfortably above any real profile or contradiction-heavy conversation;
# chosen to bound storage/CPU growth, not to limit ordinary use.
MAX_PINNED_FACTS_PER_USER = 500
MAX_CONFLICTS_PER_USER = 2_000


# A small English stop-word set so keyword retrieval matches on meaningful
# terms, not filler like "what" or "my". Kept intentionally short.
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "get", "give", "had", "has", "have", "he", "her", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "my", "of",
    "on", "or", "our", "she", "so", "that", "the", "their", "them", "then",
    "there", "they", "this", "to", "up", "us", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "you", "your",
}


# Letters, digits and combining marks (``\\w+`` on ASCII, so English
# queries are unchanged), matching how the keyword tables split text.
_QUERY_WORD = re.compile(rf"(?:\w|[{T.MARKS}])+")


def query_terms(text: str, max_terms: int = 64) -> list[str]:
    """The distinct words of a query that keyword search keys on.

    Stop words are dropped so retrieval keys on meaningful terms; if a query is
    *only* stop words we fall back to using them so it still returns something.
    Repeats are dropped, and a very long query (a pasted document) keeps only
    its ``max_terms`` longest words, so one read can't turn into a scan of
    thousands of OR terms.
    """
    terms = list(dict.fromkeys(_QUERY_WORD.findall(T.index_text(text))))
    meaningful = [t for t in terms if t not in _STOPWORDS]
    terms = meaningful or terms
    if max_terms and len(terms) > max_terms:
        keep = set(sorted(terms, key=lambda t: (-len(t), t))[:max_terms])
        terms = [t for t in terms if t in keep]
    return terms


def _fts_query(text: str, max_terms: int = 64) -> Optional[str]:
    """Turn arbitrary user text into a safe FTS5 MATCH expression (see :func:`query_terms`)."""
    terms = query_terms(text, max_terms)
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


def _sess(col: str, session_id: Optional[str]) -> tuple[str, tuple]:
    """SQL fragment + params limiting ``col`` to one session (``None`` = all)."""
    if session_id is None:
        return "", ()
    return f" AND {col} = ?", (session_id,)


def _chunks(ids: list[int], n: int = 500):
    ids = list(ids)
    for i in range(0, len(ids), n):
        yield ids[i:i + n]


BUSY_TIMEOUT_MS = 5000

# The layout version this code writes, kept in the file as ``PRAGMA
# user_version`` (0 = a store from before versioning). To change the layout:
# bump SCHEMA_VERSION and append a step to ``MIGRATIONS`` (defined after
# SQLiteStore) that takes a store from the previous version to the new one.
# Steps run in order inside one transaction; a newer file than this code
# knows is refused rather than misread.
SCHEMA_VERSION = 1


def _in_memory(path: str) -> bool:
    return path in ("", ":memory:") or "mode=memory" in path or path.startswith("file::memory:")


def is_busy(e: BaseException) -> bool:
    """True for SQLite's "database is locked" / "busy" errors, which a retry can fix."""
    return isinstance(e, sqlite3.OperationalError) and ("locked" in str(e) or "busy" in str(e))


def retry_busy(fn, attempts: int = 5, wait: float = 0.05):
    """Call ``fn``, retrying with growing waits while the file is locked by another process."""
    for i in range(attempts):
        try:
            return fn()
        except sqlite3.OperationalError as e:
            if not is_busy(e) or i == attempts - 1:
                raise
            time.sleep(wait * 2 ** i)


def _serialized(fn):
    """Run ``fn`` under the store's lock (generators hold it until exhausted or closed)."""
    if inspect.isgeneratorfunction(fn):
        @functools.wraps(fn)
        def gen(self, *args, **kwargs):
            with self._lock:
                yield from fn(self, *args, **kwargs)
        return gen

    @functools.wraps(fn)
    def call(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return call


def thread_safe(cls):
    """Class decorator: every public method of a store runs under ``self._lock``.

    One ``sqlite3`` connection used by two threads at once raises "bad
    parameter or other API misuse" or interleaves two writes into one
    transaction, so calls are serialised. The lock is reentrant: NoMem takes
    the same lock around a whole ``add()`` (see ``NoMem._lock``), which makes
    the message and all its indexes one transaction no other thread can split.
    """
    for name, fn in list(vars(cls).items()):
        if not name.startswith("_") and inspect.isfunction(fn):
            setattr(cls, name, _serialized(fn))
    cls.thread_safe = True
    return cls


@thread_safe
class SQLiteStore:
    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=BUSY_TIMEOUT_MS / 1000)
        self.conn.row_factory = sqlite3.Row
        # Several processes may share one file: wait for a lock rather than
        # fail, and use WAL so readers never block the writer.
        self.conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        if not _in_memory(path):
            retry_busy(lambda: self.conn.execute("PRAGMA journal_mode = WAL"))
        # Overwrite deleted content with zeros instead of leaving it in free
        # space, so forget() and erase_user() don't leave readable text behind.
        self.conn.execute("PRAGMA secure_delete = ON")
        self._check_version()
        self.conn.executescript(_SCHEMA)
        self.fts_tokenizer = self._create_fts()
        # None: SQLite build without FTS5 — archival keyword search is
        # disabled, everything else still works.
        self.fts_enabled = self.fts_tokenizer is not None
        self.conn.execute("CREATE TABLE IF NOT EXISTS nomem_meta (key TEXT PRIMARY KEY, value TEXT)")
        if self.fts_enabled:
            self._upgrade_fts()
        # Stores created from v0.4 on give each FTS row the message's id as its
        # rowid, so a session's keyword search can seek to that session's id
        # range instead of matching the whole store and filtering afterwards.
        # Older stores keep the filter-only path.
        self.fts_rowid_is_id = False
        if self.fts_enabled:
            row = self.conn.execute("SELECT value FROM nomem_meta WHERE key = 'fts_rowid'").fetchone()
            if row is None and self.conn.execute("SELECT 1 FROM messages_fts LIMIT 1").fetchone() is None:
                self.conn.execute("INSERT INTO nomem_meta (key, value) VALUES ('fts_rowid', 'message_id')")
                row = ("message_id",)
            self.fts_rowid_is_id = row is not None and row[0] == "message_id"
            self.conn.executescript(_NEAR_SCHEMA.format(tok=self.fts_tokenizer))
            self._backfill_near()
        self.conn.commit()
        self._migrate()

    # -- schema version ----------------------------------------------------

    def schema_version(self) -> int:
        """The layout version recorded in the file (``PRAGMA user_version``)."""
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    def _check_version(self) -> None:
        v = self.schema_version()
        if v > SCHEMA_VERSION:
            self.conn.close()
            raise RuntimeError(
                f"{self.path} was written by a newer NoMem (schema version {v}; this NoMem "
                f"reads up to {SCHEMA_VERSION}). Upgrade nomem-ai to open it.")

    def _migrate(self) -> None:
        """Bring the file to ``SCHEMA_VERSION``, one step at a time, each in its own transaction."""
        if self.schema_version() >= SCHEMA_VERSION:
            return
        with self._lock:
            self.begin()  # one process migrates; the others wait, then find it done
            try:
                for step in range(self.schema_version(), SCHEMA_VERSION):
                    MIGRATIONS[step](self)
                    self.conn.execute(f"PRAGMA user_version = {step + 1}")
                self.conn.commit()
            except BaseException:
                self.conn.rollback()
                raise

    def _create_fts(self) -> Optional[str]:
        """Create ``messages_fts`` with the Unicode tokenizer, else plain ``porter``; the one used."""
        for tok in (TOKENIZER, _OLD_TOKENIZER):
            try:
                self.conn.executescript(_FTS_SCHEMA.format(tok=tok))
                return tok
            except sqlite3.OperationalError:
                continue
        return None

    def _upgrade_fts(self) -> None:
        """Rebuild the keyword tables of a store written before the Unicode tokenizer (once).

        Both tables are derived from ``messages``, so nothing is lost; the
        rebuilt ``messages_fts`` also gets message ids as rowids.
        """
        sql = self.conn.execute("SELECT sql FROM sqlite_master WHERE name = 'messages_fts'").fetchone()[0]
        if self.fts_tokenizer != TOKENIZER or "categories" in sql:
            return
        self.conn.execute("DROP TABLE messages_fts")
        self.conn.execute("DROP TABLE IF EXISTS near_fts")
        self.conn.executescript(_FTS_SCHEMA.format(tok=TOKENIZER) + _NEAR_SCHEMA.format(tok=TOKENIZER))
        rows = self.conn.execute("SELECT id, content, user_id, session_id FROM messages ORDER BY id").fetchall()
        self.conn.executemany(
            "INSERT INTO messages_fts (rowid, content, message_id, user_id, session_id) VALUES (?, ?, ?, ?, ?)",
            ((r[0], T.index_text(r[1]), r[0], r[2], r[3]) for r in rows))
        for chunk in _chunks([r[0] for r in rows]):
            self._reindex_near(chunk)
        self.conn.execute("INSERT OR REPLACE INTO nomem_meta (key, value) VALUES ('fts_rowid', 'message_id')")
        self.conn.execute("INSERT OR REPLACE INTO nomem_meta (key, value) VALUES ('near_fts', '1')")

    def _backfill_near(self) -> None:
        """Index neighbour words for stores written before ``near_fts`` existed (once)."""
        if self.conn.execute("SELECT 1 FROM nomem_meta WHERE key = 'near_fts'").fetchone():
            return
        if self.conn.execute("SELECT 1 FROM near_fts LIMIT 1").fetchone() is None:
            ids = [r[0] for r in self.conn.execute("SELECT id FROM messages ORDER BY id")]
            for chunk in _chunks(ids):
                self._reindex_near(chunk)
        self.conn.execute("INSERT INTO nomem_meta (key, value) VALUES ('near_fts', '1')")

    # -- messages (working / archival) -----------------------------------

    def add_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        tokens: Optional[int] = None,
        metadata: Optional[dict] = None,
        created_at: Optional[float] = None,
        commit: bool = True,
    ) -> Message:
        created_at = time.time() if created_at is None else created_at
        cur = self.conn.execute(
            "INSERT INTO messages (user_id, session_id, role, content, tokens, created_at, metadata)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, session_id, role, content, tokens, created_at, json.dumps(metadata or {})),
        )
        msg_id = cur.lastrowid
        if self.fts_enabled:
            self.conn.execute(
                "INSERT INTO messages_fts (rowid, content, message_id, user_id, session_id) VALUES (?, ?, ?, ?, ?)",
                (msg_id if self.fts_rowid_is_id else None, T.index_text(content), msg_id, user_id, session_id),
            )
            prev = self.previous_id(user_id, session_id, msg_id)
            self._reindex_near([msg_id] if prev is None else [prev, msg_id])
        if commit:
            self.conn.commit()
        return Message(
            role=role,
            content=content,
            id=msg_id,
            created_at=created_at,
            tokens=tokens,
            metadata=metadata or {},
            session_id=session_id,
        )

    def recent_messages(
        self, user_id: str, session_id: str, limit: Optional[int] = None
    ) -> list[Message]:
        """Messages newest-first (most recent first), optionally capped."""
        sql = (
            "SELECT * FROM messages WHERE user_id = ? AND session_id = ? ORDER BY id DESC"
        )
        params: tuple = (user_id, session_id)
        if limit is not None:
            sql += " LIMIT ?"
            params += (limit,)
        return [self._row_to_message(r) for r in self.conn.execute(sql, params)]

    def search(
        self, user_id: str, session_id: str, query: str, k: int = 5
    ) -> list[Message]:
        """Archival retrieval via FTS5 keyword match, best matches first."""
        if not self.fts_enabled:
            return []
        match = _fts_query(query)
        if match is None:
            return []
        rows = self.conn.execute(
            "SELECT m.*, bm25(messages_fts) AS score "
            "FROM messages_fts f JOIN messages m ON m.id = f.message_id "
            "WHERE messages_fts MATCH ? AND m.user_id = ? AND m.session_id = ? "
            "ORDER BY score LIMIT ?",
            (match, user_id, session_id, k),
        )
        return [self._row_to_message(r) for r in rows]

    def fts_ranked(
        self, user_id: str, session_id: str, query: str, k: int
    ) -> list[int]:
        """Message ids by BM25 (best first)."""
        if not self.fts_enabled:
            return []
        match = _fts_query(query)
        if match is None:
            return []
        rng = self._fts_range(user_id, session_id)
        if rng is None:
            return []
        rs, rp = rng
        rows = self.conn.execute(
            "SELECT f.message_id AS id FROM messages_fts f "
            f"WHERE messages_fts MATCH ?{rs} AND f.user_id = ? AND f.session_id = ? "
            "ORDER BY bm25(messages_fts) LIMIT ?",
            (match, *rp, user_id, session_id, k),
        )
        return [int(r["id"]) for r in rows]

    def fts_scored(
        self, user_id: str, session_id: Optional[str], query: str, k: int, max_terms: int = 64
    ) -> list[tuple[int, float]]:
        """``(message_id, bm25)`` best first; higher is better (FTS5's sign flipped)."""
        if not self.fts_enabled or k <= 0:
            return []
        match = _fts_query(query, max_terms)
        if match is None:
            return []
        if session_id is None:
            top = self._fts_user_first(user_id, match, k)
            if top is not None:
                return top
        sc, sp = _sess("f.session_id", session_id)
        rng = self._fts_range(user_id, session_id)
        if rng is None:
            return []
        rs, rp = rng
        rows = self.conn.execute(
            "SELECT f.message_id AS id, bm25(messages_fts) AS s FROM messages_fts f "
            f"WHERE messages_fts MATCH ?{rs} AND f.user_id = ?{sc} "
            "ORDER BY s LIMIT ?",
            (match, *rp, user_id, *sp, k),
        )
        return [(int(r["id"]), -float(r["s"])) for r in rows]

    def _fts_user_first(self, user_id: str, match: str, k: int, widen: int = 4) -> Optional[list]:
        """User-wide BM25 top-``k`` without a per-row user filter, when that is exact.

        Filtering on the FTS table's ``user_id`` column makes SQLite read every
        matching row's stored record; at 100k messages that triples the cost
        of a query. Instead take the store-wide top ``widen * k``, keep this
        user's rows (a primary-key lookup), and return them if there are at
        least ``k`` (or the match had no more rows): the store-wide order
        restricted to one user *is* that user's order, so the result is the
        same. Otherwise (a user with a small share of a shared store) return
        ``None`` and the caller runs the filtered query.
        """
        want = max(widen * k, 200)
        rows = self.conn.execute(
            "SELECT f.message_id AS id, bm25(messages_fts) AS s FROM messages_fts f "
            "WHERE messages_fts MATCH ? ORDER BY s LIMIT ?", (match, want)).fetchall()
        mine: set[int] = set()
        for chunk in _chunks([int(r["id"]) for r in rows]):
            # Primary-key lookups; "+user_id" keeps SQLite off the user index,
            # which would walk every message of the user.
            q = f"SELECT id FROM messages WHERE id IN ({','.join('?' * len(chunk))}) AND +user_id = ?"
            mine.update(int(r[0]) for r in self.conn.execute(q, (*chunk, user_id)))
        out = [(int(r["id"]), -float(r["s"])) for r in rows if int(r["id"]) in mine]
        if len(out) >= k or len(rows) < want:
            return out[:k]
        return None

    def _fts_range(self, user_id: str, session_id: Optional[str]) -> Optional[tuple[str, tuple]]:
        """SQL narrowing an FTS match to one session's rowid range; ``None`` = no messages.

        BM25 statistics stay store-wide either way, so scores are unchanged;
        the range only lets FTS5 skip other sessions' rows instead of scoring
        them and filtering afterwards (the write path's conflict lookup runs
        this once per update cue, so it would otherwise grow with the store).
        """
        if session_id is None or not self.fts_rowid_is_id:
            return "", ()
        # Two single-aggregate queries: each is one seek on the scope index
        # (SQLite only optimises MIN/MAX when alone in a query).
        args = (user_id, session_id)
        lo = self.conn.execute("SELECT MIN(id) FROM messages WHERE user_id = ? AND session_id = ?", args).fetchone()[0]
        if lo is None:
            return None
        hi = self.conn.execute("SELECT MAX(id) FROM messages WHERE user_id = ? AND session_id = ?", args).fetchone()[0]
        return " AND f.rowid BETWEEN ? AND ?", (lo, hi)

    def in_session(self, user_id: str, session_id: Optional[str], ids) -> set[int]:
        """The subset of ``ids`` that are messages of this user's session (any session if ``None``)."""
        out: set[int] = set()
        sc, sp = _sess("+session_id", session_id)
        for chunk in _chunks(list(dict.fromkeys(ids))):
            # Primary-key lookups ("+" keeps SQLite off the user index).
            q = (f"SELECT id FROM messages WHERE id IN ({','.join('?' * len(chunk))}) "
                 f"AND +user_id = ?{sc}")
            out.update(int(r["id"]) for r in self.conn.execute(q, (*chunk, user_id, *sp)))
        return out

    def timed_ids(self, ids) -> set[int]:
        """The subset of ``ids`` whose text names a time (rows in ``times``)."""
        out: set[int] = set()
        for chunk in _chunks(list(dict.fromkeys(ids))):
            q = f"SELECT DISTINCT message_id FROM times WHERE message_id IN ({','.join('?' * len(chunk))})"
            out.update(int(r["message_id"]) for r in self.conn.execute(q, chunk))
        return out

    def in_time_ranges(self, ids, ranges: list[tuple[float, float]]) -> set[int]:
        """The subset of ``ids`` sent in, or naming a time that overlaps, any of ``ranges``."""
        out: set[int] = set()
        if not ranges:
            return out
        for chunk in _chunks(list(dict.fromkeys(ids))):
            marks = ",".join("?" * len(chunk))
            for a, b in ranges:
                q = (f"SELECT id FROM messages WHERE id IN ({marks}) AND created_at BETWEEN ? AND ? "
                     f"UNION SELECT message_id FROM times WHERE message_id IN ({marks}) "
                     "AND t_start <= ? AND t_end >= ?")
                out.update(int(r[0]) for r in self.conn.execute(q, (*chunk, a, b, *chunk, b, a)))
        return out

    def get_messages(self, ids: list[int]) -> dict[int, Message]:
        out: dict[int, Message] = {}
        for chunk in _chunks(ids):
            q = f"SELECT * FROM messages WHERE id IN ({','.join('?' * len(chunk))})"
            for r in self.conn.execute(q, chunk):
                out[r["id"]] = self._row_to_message(r)
        return out

    # -- store-wide metadata ----------------------------------------------

    def get_meta(self, key: str) -> Optional[str]:
        """A value previously set with :meth:`set_meta`, or ``None``."""
        row = self.conn.execute("SELECT value FROM nomem_meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        """Remember one store-wide string under ``key``, across processes and restarts."""
        self.conn.execute("INSERT OR REPLACE INTO nomem_meta (key, value) VALUES (?, ?)", (key, value))
        self.conn.commit()

    def recount_tokens(self, counter) -> int:
        """Recompute every message's cached ``tokens`` with ``counter``.

        Needed after the store is read with a counter whose counts aren't
        comparable to whatever counted it when written (see
        :meth:`nomem.core.NoMem.recount_tokens`). Returns how many rows were
        updated.
        """
        rows = self.conn.execute("SELECT id, role, content FROM messages").fetchall()
        for row in rows:
            tokens = counter.count_message(row["role"], row["content"])
            self.conn.execute("UPDATE messages SET tokens = ? WHERE id = ?", (tokens, row["id"]))
        self.conn.commit()
        return len(rows)

    # -- annotations ------------------------------------------------------

    def add_annotation(self, msg: Message, user_id: str, session_id: str, ann, commit: bool = True) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO annotations (message_id, user_id, session_id, importance, norm_hash, simhash, keyphrases)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (msg.id, user_id, session_id, ann.importance, ann.norm_hash, ann.simhash, json.dumps(ann.keyphrases)),
        )
        self.conn.executemany(
            "INSERT INTO entities (message_id, user_id, session_id, entity) VALUES (?, ?, ?, ?)",
            [(msg.id, user_id, session_id, e) for e in ann.entities],
        )
        self.conn.executemany(
            "INSERT INTO times (message_id, user_id, session_id, t_start, t_end) VALUES (?, ?, ?, ?, ?)",
            [(msg.id, user_id, session_id, a, b) for a, b in ann.times],
        )
        if commit:
            self.conn.commit()

    def annotations(self, ids: list[int]) -> dict[int, dict]:
        out: dict[int, dict] = {}
        for chunk in _chunks(ids):
            q = f"SELECT * FROM annotations WHERE message_id IN ({','.join('?' * len(chunk))})"
            for r in self.conn.execute(q, chunk):
                out[r["message_id"]] = dict(r)
        return out

    def find_by_hash(self, user_id: str, session_id: str, norm_hash: str, before_id: int) -> Optional[int]:
        row = self.conn.execute(
            "SELECT message_id FROM annotations WHERE user_id = ? AND session_id = ? AND norm_hash = ?"
            " AND message_id < ? ORDER BY message_id LIMIT 1",
            (user_id, session_id, norm_hash, before_id),
        ).fetchone()
        return int(row["message_id"]) if row else None

    def entity_ranked(self, user_id: str, session_id: Optional[str], ents: list[str], k: int,
                      max_df: Optional[int] = None) -> list[int]:
        """Messages mentioning the most query entities (rarest entities weigh most).

        Entities found in more than ``max_df`` messages (e.g. the user's own
        name in a transcript) say nothing about relevance and are ignored.
        """
        if not ents:
            return []
        having = f" HAVING COUNT(*) <= {int(max_df)}" if max_df else ""
        sc, sp = _sess("session_id", session_id)
        esc, esp = _sess("e.session_id", session_id)
        q = (
            "SELECT e.message_id AS id, SUM(1.0 / df.n) AS score FROM entities e "
            f"JOIN (SELECT entity, COUNT(*) AS n FROM entities WHERE user_id = ?{sc} "
            f"AND entity IN ({','.join('?' * len(ents))}) GROUP BY entity{having}) df ON df.entity = e.entity "
            f"WHERE e.user_id = ?{esc} AND e.entity IN ({','.join('?' * len(ents))}) "
            "GROUP BY e.message_id ORDER BY score DESC, e.message_id DESC LIMIT ?"
        )
        # The repeated entity list lets SQLite seek the (user, entity) index
        # rather than scan every entity row of the user (879k at 100k messages).
        rows = self.conn.execute(q, (user_id, *sp, *ents, user_id, *esp, *ents, k))
        return [int(r["id"]) for r in rows]

    def time_ranked(self, user_id: str, session_id: Optional[str], ranges: list[tuple[float, float]], k: int) -> list[int]:
        """Messages sent in, or talking about, any of the given time ranges."""
        ids: list[int] = []
        sc, sp = _sess("session_id", session_id)
        for a, b in ranges:
            rows = self.conn.execute(
                f"SELECT id FROM (SELECT id FROM messages WHERE user_id = ?{sc} "
                "AND created_at BETWEEN ? AND ? UNION SELECT message_id AS id FROM times "
                f"WHERE user_id = ?{sc} AND t_start <= ? AND t_end >= ?) "
                "ORDER BY id DESC LIMIT ?",
                (user_id, *sp, a, b, user_id, *sp, b, a, k),
            )
            ids += [int(r["id"]) for r in rows]
        seen: set[int] = set()
        return [i for i in ids if not (i in seen or seen.add(i))][:k]

    def previous_id(self, user_id: str, session_id: str, msg_id: int) -> Optional[int]:
        """The id of the message before ``msg_id`` in its session, if any."""
        return self.conn.execute(
            "SELECT MAX(id) FROM messages WHERE user_id = ? AND session_id = ? AND id < ?",
            (user_id, session_id, msg_id)).fetchone()[0]

    def near_contents(self, msg_id: int) -> Optional[tuple[str, str, str, str]]:
        """``(user_id, session_id, previous, next)`` for one message: the text of
        the turns either side, "" at a session's edge or when either turn is
        longer than ``NEAR_CHARS``; None if the message is gone."""
        row = self.conn.execute("SELECT user_id, session_id, length(content) AS n FROM messages WHERE id = ?",
                                (msg_id,)).fetchone()
        if row is None:
            return None
        u, sid = row["user_id"], row["session_id"]
        if row["n"] > NEAR_CHARS:
            return u, sid, "", ""
        out = []
        for op, order in (("<", "DESC"), (">", "ASC")):
            r = self.conn.execute(
                f"SELECT content FROM messages WHERE user_id = ? AND session_id = ? AND id {op} ?"
                f" ORDER BY id {order} LIMIT 1", (u, sid, msg_id)).fetchone()
            out.append(r[0] if r and len(r[0]) <= NEAR_CHARS else "")
        return u, sid, out[0], out[1]

    def _near_text(self, msg_id: int) -> Optional[tuple[str, str, str]]:
        """``(text, user_id, session_id)`` for one message's ``near_fts`` row; None if it is gone."""
        got = self.near_contents(msg_id)
        if got is None:
            return None
        u, sid, prev, nxt = got
        return T.index_text(" ".join(t for t in (prev, nxt) if t)), u, sid

    def _reindex_near(self, ids) -> None:
        """Rebuild the ``near_fts`` rows of ``ids`` from the messages as they stand."""
        if not self.fts_enabled:
            return
        for i in dict.fromkeys(int(i) for i in ids):
            self.conn.execute("DELETE FROM near_fts WHERE rowid = ?", (i,))
            got = self._near_text(i)
            if got and got[0]:
                self.conn.execute(
                    "INSERT INTO near_fts (rowid, content, user_id, session_id) VALUES (?, ?, ?, ?)",
                    (i, *got))

    def near_scored(self, user_id: str, session_id: Optional[str], query: str, k: int,
                    max_terms: int = 64) -> list[tuple[int, float]]:
        """``(message_id, bm25)`` over neighbour words, best first; higher is better."""
        if not self.fts_enabled or k <= 0:
            return []
        match = _fts_query(query, max_terms)
        if match is None:
            return []
        if session_id is None:
            rs, rp = "", ()
        else:
            ids = self.conn.execute("SELECT MIN(id), MAX(id) FROM messages WHERE user_id = ? AND session_id = ?",
                                    (user_id, session_id)).fetchone()
            if ids[0] is None:
                return []
            rs, rp = " AND rowid BETWEEN ? AND ?", tuple(ids)
        sc, sp = _sess("session_id", session_id)
        rows = self.conn.execute(
            f"SELECT rowid AS id, bm25(near_fts) AS s FROM near_fts WHERE near_fts MATCH ?{rs}"
            f" AND user_id = ?{sc} ORDER BY s LIMIT ?", (match, *rp, user_id, *sp, k))
        return [(int(r["id"]), -float(r["s"])) for r in rows]

    def neighbors(self, user_id: str, session_id: Optional[str], ids: list[int],
                  span: int = 1) -> dict[int, list[int]]:
        """For each id, the ids of the ``span`` turns before and after it.

        Neighbours never cross a session boundary: with ``session_id=None``
        each id's neighbours come from its own session.
        """
        out: dict[int, list[int]] = {}
        own = "(SELECT session_id FROM messages WHERE id = ?)"
        for i in ids:
            sess = (own, i) if session_id is None else ("?", session_id)
            rows = self.conn.execute(
                f"SELECT id FROM (SELECT id FROM messages WHERE user_id = ? AND session_id = {sess[0]} AND id < ? "
                "ORDER BY id DESC LIMIT ?) UNION SELECT id FROM (SELECT id FROM messages WHERE "
                f"user_id = ? AND session_id = {sess[0]} AND id > ? ORDER BY id LIMIT ?)",
                (user_id, sess[1], i, span, user_id, sess[1], i, span),
            )
            out[i] = [int(r["id"]) for r in rows]
        return out

    # -- vectors -----------------------------------------------------------

    def add_vector(self, msg_id: int, user_id: str, session_id: str, vec: bytes, commit: bool = True) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO vectors (message_id, user_id, session_id, vec) VALUES (?, ?, ?, ?)",
            (msg_id, user_id, session_id, vec),
        )
        if commit:
            self.conn.commit()

    def vectors(self, user_id: str, session_id: Optional[str]) -> list[tuple[int, bytes]]:
        sc, sp = _sess("session_id", session_id)
        rows = self.conn.execute(
            f"SELECT message_id, vec FROM vectors WHERE user_id = ?{sc} ORDER BY message_id",
            (user_id, *sp),
        )
        return [(int(r[0]), r[1]) for r in rows]

    def iter_vectors(self, user_id: str, session_id: Optional[str]):
        """Like :meth:`vectors`, streamed (no list of every blob in memory)."""
        sc, sp = _sess("session_id", session_id)
        for r in self.conn.execute(
                f"SELECT message_id, vec FROM vectors WHERE user_id = ?{sc} ORDER BY message_id",
                (user_id, *sp)):
            yield int(r[0]), r[1]

    def count_vectors(self, user_id: str, session_id: Optional[str]) -> int:
        sc, sp = _sess("session_id", session_id)
        return int(self.conn.execute(
            f"SELECT COUNT(*) FROM vectors WHERE user_id = ?{sc}", (user_id, *sp)).fetchone()[0])

    # -- slots (structured facts with validity windows) --------------------

    def current_slots(self, user_id: str, subject: Optional[str] = None,
                      attribute: Optional[str] = None) -> list[dict]:
        sql = "SELECT * FROM slots WHERE user_id = ? AND valid_to IS NULL"
        params: list = [user_id]
        if subject is not None:
            sql += " AND subject = ?"
            params.append(subject)
        if attribute is not None:
            sql += " AND attribute = ?"
            params.append(attribute)
        return [dict(r) for r in self.conn.execute(sql + " ORDER BY id", params)]

    def slot_history(self, user_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM slots WHERE user_id = ? ORDER BY id", (user_id,))]

    def add_slot(self, user_id: str, subject: str, attribute: str, value: str, multi: bool,
                 valid_from: float, source_message_id: Optional[int], commit: bool = True) -> int:
        cur = self.conn.execute(
            "INSERT INTO slots (user_id, subject, attribute, value, multi, valid_from, source_message_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, subject, attribute, value, int(multi), valid_from, source_message_id),
        )
        if commit:
            self.conn.commit()
        return int(cur.lastrowid)

    def close_slot(self, slot_id: int, valid_to: float, closed_by: Optional[int], commit: bool = True) -> None:
        self.conn.execute("UPDATE slots SET valid_to = ?, closed_by = ? WHERE id = ?",
                          (valid_to, closed_by, slot_id))
        if commit:
            self.conn.commit()

    def slots_from_messages(self, user_id: str, ids: list[int]) -> dict[int, list[dict]]:
        out: dict[int, list[dict]] = {}
        for chunk in _chunks(ids):
            q = (f"SELECT * FROM slots WHERE user_id = ? AND source_message_id IN "
                 f"({','.join('?' * len(chunk))})")
            for r in self.conn.execute(q, (user_id, *chunk)):
                out.setdefault(r["source_message_id"], []).append(dict(r))
        return out

    # -- conflicts (contradicting memories, both kept) ----------------------

    def add_frame(self, user_id: str, session_id: str, frame_hash: str, message_id: int,
                  speaker: str, sentence: str, created_at: float) -> None:
        self.conn.execute(
            "INSERT INTO frames (user_id, session_id, frame_hash, message_id, speaker, sentence, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, session_id, frame_hash, message_id, speaker, sentence, created_at),
        )

    def frames_like(self, user_id: str, frame_hash: str, speaker: str, before_id: int,
                    limit: int = 5) -> list[dict]:
        """Earlier sentences with the same frame and speaker, latest first."""
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM frames WHERE user_id = ? AND frame_hash = ? AND speaker = ? AND message_id < ?"
            " ORDER BY created_at DESC, message_id DESC LIMIT ?",
            (user_id, frame_hash, speaker, before_id, limit))]

    def add_conflict(self, user_id: str, older_id: int, newer_id: int, kind: str, detail: str,
                     confidence: float, attribute: Optional[str] = None) -> None:
        """Link two contradicting memories. The stronger evidence wins a repeat.

        Bounded per user at :data:`MAX_CONFLICTS_PER_USER`: once at the cap,
        the lowest-confidence row is evicted to make room, so one user's
        contradiction table can't grow without limit.
        """
        self.conn.execute(
            "INSERT INTO conflicts (user_id, older_id, newer_id, kind, attribute, detail, confidence)"
            " VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(older_id, newer_id) DO UPDATE SET"
            " kind = excluded.kind, attribute = excluded.attribute, detail = excluded.detail,"
            " confidence = excluded.confidence WHERE excluded.confidence > conflicts.confidence",
            (user_id, older_id, newer_id, kind, attribute, detail, confidence),
        )
        n = self.conn.execute(
            "SELECT COUNT(*) AS n FROM conflicts WHERE user_id = ?", (user_id,)).fetchone()["n"]
        if n > MAX_CONFLICTS_PER_USER:
            self.conn.execute(
                "DELETE FROM conflicts WHERE user_id = ? AND id NOT IN ("
                " SELECT id FROM conflicts WHERE user_id = ?"
                " ORDER BY confidence DESC, id DESC LIMIT ?)",
                (user_id, user_id, MAX_CONFLICTS_PER_USER),
            )

    def conflicts(self, user_id: str, ids: Optional[list[int]] = None) -> list[dict]:
        """Conflicts touching any of ``ids`` (all of the user's when ``None``)."""
        if ids is None:
            return [dict(r) for r in self.conn.execute(
                "SELECT * FROM conflicts WHERE user_id = ? ORDER BY id", (user_id,))]
        out: dict[int, dict] = {}
        for chunk in _chunks(ids):
            ph = ",".join("?" * len(chunk))
            for r in self.conn.execute(
                f"SELECT * FROM conflicts WHERE user_id = ? AND (older_id IN ({ph}) OR newer_id IN ({ph}))",
                (user_id, *chunk, *chunk)):
                out[r["id"]] = dict(r)
        return [out[k] for k in sorted(out)]

    def commit(self) -> None:
        self.conn.commit()

    def checkpoint(self) -> None:
        """In WAL mode, move the log into the file and empty it.

        ``secure_delete`` zeroes deleted text in the new copy of a page, but
        the log still holds the old copies until a checkpoint; this makes a
        deletion reach the disk at once. A reader in another process can
        hold the log back; :meth:`scrub` and the next checkpoint finish it.
        """
        if not _in_memory(self.path):
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def begin(self) -> None:
        """Start a write transaction, taking the file's write lock now.

        A deferred transaction that reads first and writes later can hit
        "database is locked" with no wait when another process writes at the
        same time; ``BEGIN IMMEDIATE`` waits up to ``busy_timeout`` instead.
        """
        if not self.conn.in_transaction:
            self.conn.execute("BEGIN IMMEDIATE")

    def rollback(self) -> None:
        """Undo everything written since the last commit (a failed ``add()``)."""
        self.conn.rollback()

    def count_messages(self, user_id: str, session_id: Optional[str]) -> int:
        sc, sp = _sess("session_id", session_id)
        row = self.conn.execute(
            f"SELECT COUNT(*) AS n FROM messages WHERE user_id = ?{sc}",
            (user_id, *sp),
        ).fetchone()
        return int(row["n"])

    # -- facts (core) ----------------------------------------------------

    def upsert_fact(self, user_id: str, key: str, value: str) -> None:
        """Pin a fact. Bounded per user at :data:`MAX_PINNED_FACTS_PER_USER`:

        once at the cap, pinning a new key evicts the least recently updated
        one, so one user's pinned-fact table can't grow without limit.
        """
        self.conn.execute(
            "INSERT INTO facts (user_id, key, value, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(user_id, key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (user_id, key, value, time.time()),
        )
        n = self.conn.execute(
            "SELECT COUNT(*) AS n FROM facts WHERE user_id = ?", (user_id,)).fetchone()["n"]
        if n > MAX_PINNED_FACTS_PER_USER:
            self.conn.execute(
                "DELETE FROM facts WHERE user_id = ? AND key NOT IN ("
                " SELECT key FROM facts WHERE user_id = ?"
                " ORDER BY updated_at DESC, key DESC LIMIT ?)",
                (user_id, user_id, MAX_PINNED_FACTS_PER_USER),
            )
        self.conn.commit()

    def get_facts(self, user_id: str) -> dict[str, str]:
        rows = self.conn.execute(
            "SELECT key, value FROM facts WHERE user_id = ? ORDER BY key", (user_id,)
        )
        return {r["key"]: r["value"] for r in rows}

    # -- deletion and lookup (used by forget() and the framework adapters) --

    def delete_messages(self, user_id: str, ids: list[int], commit: bool = True) -> int:
        """Delete messages and everything derived from them. Returns how many went.

        Slot facts a deleted message created are removed; facts it had closed
        are reopened, so the store reads as if the message was never written.
        """
        ids = [int(i) for i in ids]
        gone = 0
        # Neighbours hold a deleted message's words in their near_fts rows.
        near = self.neighbors(user_id, None, ids) if self.fts_enabled else {}
        for chunk in _chunks(ids):
            ph = ",".join("?" * len(chunk))
            args = (user_id, *chunk)
            cur = self.conn.execute(f"DELETE FROM messages WHERE user_id = ? AND id IN ({ph})", args)
            gone += cur.rowcount
            if self.fts_enabled and self.fts_rowid_is_id:
                self.conn.execute(
                    f"DELETE FROM messages_fts WHERE rowid IN ({ph}) AND user_id = ?", (*chunk, user_id))
            elif self.fts_enabled:
                self.conn.execute(
                    f"DELETE FROM messages_fts WHERE user_id = ? AND message_id IN ({ph})", args)
            if self.fts_enabled:
                self.conn.execute(f"DELETE FROM near_fts WHERE rowid IN ({ph}) AND user_id = ?", (*chunk, user_id))
            for table in ("annotations", "entities", "times", "vectors", "frames"):
                self.conn.execute(
                    f"DELETE FROM {table} WHERE user_id = ? AND message_id IN ({ph})", args)
            self.conn.execute(
                f"DELETE FROM conflicts WHERE user_id = ? AND (older_id IN ({ph}) OR newer_id IN ({ph}))",
                (user_id, *chunk, *chunk))
            self.conn.execute(
                f"DELETE FROM slots WHERE user_id = ? AND source_message_id IN ({ph})", args)
            self.conn.execute(
                f"UPDATE slots SET valid_to = NULL, closed_by = NULL"
                f" WHERE user_id = ? AND closed_by IN ({ph})", args)
        gone_ids = set(ids)
        self._reindex_near(j for v in near.values() for j in v if j not in gone_ids)
        if commit:
            self.conn.commit()
            self.checkpoint()
        return gone

    # Every table that holds rows for a user (the FTS index is handled apart).
    _USER_TABLES = ("messages", "summaries", "annotations", "entities", "times", "slots",
                    "vectors", "frames", "conflicts", "facts")

    def erase_user(self, user_id: str) -> dict[str, int]:
        """Delete everything stored for ``user_id``, then :meth:`scrub` the file.

        Messages in every session, pinned and extracted facts, and every index
        built from them go. Returns rows deleted per table (non-zero only).
        """
        gone: dict[str, int] = {}
        for table in self._USER_TABLES:
            n = self.conn.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,)).rowcount
            if n:
                gone[table] = n
        if self.fts_enabled:
            self.conn.execute("DELETE FROM messages_fts WHERE user_id = ?", (user_id,))
            self.conn.execute("DELETE FROM near_fts WHERE user_id = ?", (user_id,))
        self.conn.commit()
        self.scrub()
        return gone

    def scrub(self) -> None:
        """Remove what deleted rows left behind in the file.

        ``secure_delete`` zeroes freed space, but the keyword index keeps the
        terms of deleted rows until it is rebuilt, and pages written before
        ``secure_delete`` was on (stores from NoMem 0.4.0 and earlier) can
        still hold old copies. This rebuilds the keyword index, rewrites the
        whole file with ``VACUUM`` and, in WAL mode, truncates the log. It
        takes time in proportion to the store's size.
        """
        if self.fts_enabled:
            self.conn.execute("INSERT INTO messages_fts(messages_fts) VALUES ('optimize')")
            self.conn.execute("INSERT INTO near_fts(near_fts) VALUES ('optimize')")
            self.conn.commit()
        self.conn.execute("VACUUM")
        self.checkpoint()

    def session_ids(self, user_id: str) -> list[str]:
        """This user's sessions with stored messages, oldest first."""
        return [r[0] for r in self.conn.execute(
            "SELECT session_id FROM messages WHERE user_id = ? GROUP BY session_id ORDER BY MIN(id)",
            (user_id,))]

    def message_ids(self, user_id: str, session_id: str) -> list[int]:
        return [r[0] for r in self.conn.execute(
            "SELECT id FROM messages WHERE user_id = ? AND session_id = ? ORDER BY id",
            (user_id, session_id))]

    def user_ids(self, prefix: str = "") -> list[str]:
        """Distinct user ids with stored messages, optionally starting with ``prefix``."""
        esc = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return [r[0] for r in self.conn.execute(
            "SELECT DISTINCT user_id FROM messages WHERE user_id LIKE ? ESCAPE '\\' ORDER BY user_id",
            (esc + "%",))]

    def messages_with_meta(self, user_id: str, session_id: str, key: str,
                           value: Optional[str] = None) -> list[Message]:
        """Messages whose metadata has ``key`` (equal to ``value`` if given), oldest first."""
        path = "$." + key
        sql = ("SELECT * FROM messages WHERE user_id = ? AND session_id = ?"
               " AND json_extract(metadata, ?) IS NOT NULL")
        params: list = [user_id, session_id, path]
        if value is not None:
            sql += " AND json_extract(metadata, ?) = ?"
            params += [path, value]
        return [self._row_to_message(r) for r in self.conn.execute(sql + " ORDER BY id", params)]

    # -- helpers ---------------------------------------------------------

    def _row_to_message(self, row: sqlite3.Row) -> Message:
        return Message(
            role=row["role"],
            content=row["content"],
            id=row["id"],
            created_at=row["created_at"],
            tokens=row["tokens"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            session_id=row["session_id"],
        )

    def close(self) -> None:
        self.conn.close()


def _baseline(store: "SQLiteStore") -> None:
    """0 -> 1: unversioned stores (NoMem 0.6 and earlier).

    Their older layouts (FTS rowids, the neighbour index, the Unicode
    tokenizer) are already upgraded in place on open; version 1 records it.
    """


# MIGRATIONS[v] takes a store from version v to v + 1.
MIGRATIONS = [_baseline]
assert len(MIGRATIONS) == SCHEMA_VERSION


POSTGRES_PREFIXES = ("postgresql://", "postgres://")


def open_store(db):
    """A store for ``db``: a SQLite path or ``":memory:"``, a Postgres URL, or a store object.

    ``postgresql://...`` (or ``postgres://...``) opens a
    :class:`~nomem.pg_store.PostgresStore` (``pip install nomem-ai[postgres]``);
    any other string is a SQLite file. Anything that is not a string is taken
    to be a store already and returned as is.
    """
    if not isinstance(db, str):
        return db
    if db.startswith(POSTGRES_PREFIXES):
        from .pg_store import PostgresStore  # lazy: psycopg is an optional extra

        return PostgresStore(db)
    return SQLiteStore(db)
