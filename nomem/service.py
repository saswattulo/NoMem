"""A shared, thread-safe NoMem for servers.

:class:`MemoryService` keeps one SQLite file and hands out a :class:`NoMem`
per ``(user_id, session_id)``, so the HTTP API and the MCP server can serve
many users and sessions from one process.

Locking: calls for the same user run one at a time (a striped per-user
lock), so one user's slow call never queues another user's. While the store
is not thread-safe itself (``store.thread_safe`` false), calls also share one
store lock. A call that waits longer than ``lock_timeout`` for a lock raises
:class:`ServiceBusy` instead of hanging; :meth:`MemoryService.health` reports
how long locks are held and waited for. At most ``max_cached`` per-session
:class:`NoMem` objects are kept (least recently used go first).

Everything returned is plain JSON-ready data (dicts, lists, strings, numbers).
"""

from __future__ import annotations

import threading
import time
import zlib
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Optional

from .core import NoMem
from .guard import instruction_flags
from .store import open_store
from .tokens import default_counter

VALID_ROLES = ("user", "assistant", "system", "tool")
_STRIPES = 64  # per-user lock stripes


class ServiceBusy(RuntimeError):
    """A call waited longer than ``lock_timeout`` for its lock."""


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _message(m) -> dict:
    return {
        "id": m.id,
        "role": m.role,
        "content": m.content,
        "dated_content": m.dated_content,
        "created_at": _iso(m.created_at),
        "tokens": m.tokens,
        "metadata": m.metadata or {},
        "session_id": m.session_id,
        "flags": (m.metadata or {}).get("instruction_flags", instruction_flags(m.content)),
    }


class MemoryService:
    """Many users and sessions over one SQLite file.

    Args:
        db: SQLite path (or ``":memory:"``), created if missing, or a Postgres
            URL (``postgresql://...``, ``pip install nomem-ai[postgres]``).
        max_tokens: Default context budget; each :meth:`context` call may
            pass its own.
        core: Default persona/rules placed first in every context.
        embedder: ``"none"`` (default, model-free), ``"model2vec"``
            (``pip install nomem[embed]``), ``"hashing"``, or an
            :class:`~nomem.embed.Embedder` instance.
        **nomem_kwargs: Passed to every :class:`NoMem` (``retrieval_top_k``,
            ``archival_ratio``, ``facts_ratio``, ``scope`` ...). ``scope="user"``
            makes search and context read every session of the user by
            default; each :meth:`search` / :meth:`context` call can override it.
            ``guard_memories`` defaults to ``True`` here: retrieved memories
            come fenced as quoted data, with instruction-like lines flagged.
        scrub: Clean deleted text out of the file on :meth:`forget` and
            :meth:`clear` (default ``True``; see :meth:`NoMem.forget`).
        max_cached: Most per-session :class:`NoMem` objects kept in memory.
        lock_timeout: Seconds a call waits for its lock before
            :class:`ServiceBusy`.
    """

    def __init__(self, db: str = "nomem.db", *, max_tokens: int = 3000, core: str = "",
                 embedder: Any = "none", scrub: bool = True, max_cached: int = 1024,
                 lock_timeout: float = 30.0, **nomem_kwargs):
        if max_cached < 1:
            raise ValueError("max_cached must be >= 1")
        self.store = open_store(db)
        self.max_tokens = max_tokens
        self.core = core
        self.embedder = _make_embedder(embedder)
        self.scrub = scrub
        self.max_cached = max_cached
        self.lock_timeout = lock_timeout
        nomem_kwargs.setdefault("counter", default_counter())  # one counter, one warning
        nomem_kwargs.setdefault("guard_memories", True)
        self.kwargs = nomem_kwargs
        self._user_locks = [threading.RLock() for _ in range(_STRIPES)]
        self._store_lock = threading.RLock()
        self._shared_store = not getattr(self.store, "thread_safe", False)
        self._cache_lock = threading.Lock()  # guards _mems and _stats only, never held long
        self._mems: OrderedDict[tuple[str, str], NoMem] = OrderedDict()
        self._stats = {"waiting": 0, "max_wait_ms": 0.0, "busy": 0, "held_since": {}}

    # -- locking ---------------------------------------------------------

    def _acquire(self, lock, what: str) -> None:
        start = time.monotonic()
        with self._cache_lock:
            self._stats["waiting"] += 1
        ok = lock.acquire(timeout=self.lock_timeout)
        waited = (time.monotonic() - start) * 1000
        with self._cache_lock:
            self._stats["waiting"] -= 1
            self._stats["max_wait_ms"] = max(self._stats["max_wait_ms"], waited)
            if not ok:
                self._stats["busy"] += 1
        if not ok:
            raise ServiceBusy(f"{what} busy for over {self.lock_timeout:g} s; try again")

    def _locked(self, user_id: str) -> "_Held":
        """Hold ``user_id``'s lock (and the store lock while the store isn't thread-safe)."""
        ulock = self._user_locks[zlib.crc32((user_id or "default").encode()) % _STRIPES]
        return _Held(self, [(ulock, "this user")] + ([(self._store_lock, "the store")]
                                                      if self._shared_store else []))

    def locked(self, user_id: str) -> "_Held":
        """Context manager holding ``user_id``'s lock, for code that uses :meth:`_mem` directly."""
        return self._locked(user_id)

    def exclusive(self) -> "_Held":
        """Context manager holding every lock: no other call runs meanwhile."""
        return _Held(self, [(lk, "a user") for lk in self._user_locks] + [(self._store_lock, "the store")])

    @property
    def _lock(self) -> "_Held":  # pre-0.7 name, kept for integrations written against it
        return self.exclusive()

    def health(self) -> dict:
        """Lock state: calls waiting, the longest wait so far and the current hold, in ms."""
        with self._cache_lock:
            held = [time.monotonic() - t for t in self._stats["held_since"].values()]
            out = {"waiting": self._stats["waiting"],
                   "max_wait_ms": round(self._stats["max_wait_ms"], 1),
                   "held_ms": round(max(held) * 1000, 1) if held else 0.0,
                   "busy_errors": self._stats["busy"], "cached_sessions": len(self._mems)}
        slow = out["held_ms"] > self.lock_timeout * 1000 / 2 or out["waiting"] > 8
        return {"status": "degraded" if slow else "ok", "lock": out}

    def _mem(self, user_id: str, session_id: str) -> NoMem:
        key = (user_id or "default", session_id or "default")
        with self._cache_lock:
            mem = self._mems.get(key)
            if mem is not None:
                self._mems.move_to_end(key)
                return mem
        mem = NoMem(self.max_tokens, self.core, user_id=key[0], session_id=key[1],
                    db=self.store, embedder=self.embedder, **self.kwargs)
        with self._cache_lock:
            self._mems[key] = mem
            while len(self._mems) > self.max_cached:
                self._mems.popitem(last=False)
        return mem

    # -- write -----------------------------------------------------------

    def add(self, content: str, role: str = "user", *, user_id: str = "default",
            session_id: str = "default", timestamp: Optional[float] = None,
            metadata: Optional[dict] = None, caption=None,
            provenance: Optional[dict] = None) -> dict:
        """Store one message verbatim. Returns it with its id, conflicts and flags.

        ``caption`` (a string or list) describes an attached image or file; see
        :meth:`NoMem.add`. With a caption, ``content`` may be empty.

        ``provenance`` (who wrote it: ``{"via": "http", "key": ..., "tool": ...}``)
        is kept in ``metadata["provenance"]``, and the names of any
        :mod:`nomem.guard` rules the text trips in ``metadata["instruction_flags"]``;
        values a client put under those two keys are replaced.
        """
        if caption is not None and not isinstance(caption, (str, list)):
            raise ValueError("caption must be a string or a list of strings")
        if not isinstance(content, str) or not (content.strip() or caption):
            raise ValueError("content must be a non-empty string")
        if role not in VALID_ROLES:
            raise ValueError(f"role must be one of {', '.join(VALID_ROLES)}")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        metadata = dict(metadata or {})
        metadata["provenance"] = dict(provenance or {"via": "python"})
        metadata["instruction_flags"] = instruction_flags(content)
        with self._locked(user_id):
            mem = self._mem(user_id, session_id)
            msg = mem.add(role, content, metadata=metadata, timestamp=timestamp, caption=caption)
            conflicts = [c for c in mem.conflicts(msg.id) if c["newer_id"] == msg.id]
            return _message(msg) | {"conflicts": [_conflict(c) for c in conflicts]}

    def add_many(self, messages: list[dict], *, user_id: str = "default",
                 session_id: str = "default", provenance: Optional[dict] = None) -> list[dict]:
        """Store several ``{"role", "content", "timestamp"?, "metadata"?, "caption"?}`` messages in order."""
        out = []
        for m in messages:
            if not isinstance(m, dict):
                raise ValueError("each message must be an object with role and content")
            out.append(self.add(m.get("content", ""), m.get("role", "user"), user_id=user_id,
                                session_id=session_id, timestamp=m.get("timestamp"),
                                metadata=m.get("metadata"), caption=m.get("caption"),
                                provenance=provenance))
        return out

    def remember(self, key: str, value: str, *, user_id: str = "default") -> dict:
        """Pin a durable fact for a user (shown on the Known-facts card)."""
        if not key or not value:
            raise ValueError("key and value are required")
        with self._locked(user_id):
            self._mem(user_id, "default").remember(key, value)
            return {"key": key, "value": value}

    def forget(self, message_ids, *, user_id: str = "default", session_id: str = "default") -> dict:
        """Delete this user's messages by id (one id or a list). Returns how many were deleted.

        Only the user's own messages can go; other ids are ignored. With
        ``scrub`` on (the default) the deleted text is cleaned out of the file.
        """
        ids = [message_ids] if isinstance(message_ids, int) else list(message_ids or [])
        if any(isinstance(i, bool) or not isinstance(i, int) for i in ids):
            raise ValueError("message ids must be integers")
        with self._locked(user_id):
            return {"deleted": self._mem(user_id, session_id).forget(ids, scrub=self.scrub)}

    def clear(self, *, user_id: str = "default", session_id: str = "default") -> dict:
        """Delete every message of one user's session. Pinned facts stay."""
        with self._locked(user_id):
            return {"deleted": self._mem(user_id, session_id).forget_session(scrub=self.scrub)}

    def erase_user(self, user_id: str) -> dict:
        """Delete everything stored for ``user_id``, in every session, and scrub the file.

        Pinned facts go too. Returns ``{"deleted": {table: rows}}``.
        """
        if not user_id:
            raise ValueError("user_id is required")
        with self._locked(user_id):
            gone = self._mem(user_id, "default").erase_user()
            with self._cache_lock:
                for key in [k for k in self._mems if k[0] == user_id]:
                    del self._mems[key]
            return {"deleted": gone}

    # -- read ------------------------------------------------------------

    def context(self, query: Optional[str] = None, *, user_id: str = "default",
                session_id: str = "default", max_tokens: Optional[int] = None,
                explain: bool = False, scope: Optional[str] = None) -> dict:
        """Build a token-budgeted context, optionally with the decision log."""
        with self._locked(user_id):
            mem = self._mem(user_id, session_id)
            mem.max_tokens = int(max_tokens or self.max_tokens)
            if mem.max_tokens < 1:
                raise ValueError("max_tokens must be >= 1")
            res = mem.build_context(query=query or None, scope=scope or None)
            out = {"text": res.text, "messages": res.messages,
                   "tokens_used": res.tokens_used, "max_tokens": res.max_tokens,
                   "usage": res.usage()}
            if explain:
                out["explain"] = res.explain()
                out["log"] = [{"action": e.action, "tier": e.tier, "detail": e.detail,
                               "tokens": e.tokens, "budget_remaining": e.budget_remaining}
                              for e in res.log]
            return out

    def search(self, query: str, *, user_id: str = "default", session_id: str = "default",
               k: int = 5, scope: Optional[str] = None) -> list[dict]:
        """Best ``k`` stored messages for ``query``, with scores and the rankers that found them."""
        if not query:
            raise ValueError("query is required")
        with self._locked(user_id):
            hits = self._mem(user_id, session_id).search_hits(query, int(k), scope=scope or None)
            return [_message(h.message) | {"score": round(h.score, 6), "reasons": h.reasons}
                    for h in hits]

    def facts(self, *, user_id: str = "default", history: bool = False) -> dict:
        """Current slot facts and pinned facts; with ``history``, superseded ones too."""
        with self._locked(user_id):
            mem = self._mem(user_id, "default")
            rows = mem.fact_history() if history else mem.facts()
            return {
                "facts": [_slot(r) for r in rows],
                "pinned": self.store.get_facts(mem.user_id),
            }

    def conflicts(self, *, user_id: str = "default") -> list[dict]:
        """Every pair of memories where a newer one may change an older one."""
        with self._locked(user_id):
            return [_conflict(c) for c in self._mem(user_id, "default").conflicts()]

    def stats(self, *, user_id: str = "default", session_id: str = "default") -> dict:
        with self._locked(user_id):
            return {"user_id": user_id, "session_id": session_id,
                    "messages": self._mem(user_id, session_id).message_count()}

    def users(self, prefix: str = "") -> list[str]:
        """User ids with stored memory, optionally filtered by prefix."""
        return self.store.user_ids(prefix)

    def sessions(self, *, user_id: str = "default") -> list[str]:
        """This user's session ids that hold messages, oldest first."""
        with self._locked(user_id):
            return self._mem(user_id, "default").sessions()

    def messages(self, *, user_id: str = "default", session_id: str = "default",
                limit: int = 50) -> list[dict]:
        """This session's messages, most recent first."""
        with self._locked(user_id):
            self._mem(user_id, session_id)  # opens the store for this user
            return [_message(m) for m in self.store.recent_messages(user_id, session_id, limit)]

    def close(self) -> None:
        with self._store_lock:
            self.store.close()


class _Held:
    """Re-usable, re-entrant context manager over a list of locks.

    Enter takes them in order (raising :class:`ServiceBusy` on timeout); exit
    releases what that enter took. Safe to share between threads and to nest.
    """

    def __init__(self, service: MemoryService, locks: list):
        self.service, self.locks = service, locks
        self._local = threading.local()

    def _stack(self) -> list:
        if not hasattr(self._local, "stack"):
            self._local.stack = []
        return self._local.stack

    def __enter__(self):
        svc, taken = self.service, []
        self._stack().append(taken)
        try:
            for lock, what in self.locks:
                svc._acquire(lock, what)
                taken.append(lock)
        except BaseException:
            self.__exit__()
            raise
        if taken:  # a hold of any lock counts, so health sees stuck users with thread-safe stores
            with svc._cache_lock:
                svc._stats["held_since"][id(taken)] = time.monotonic()
        return self

    def __exit__(self, *exc):
        taken = self._stack().pop()
        with self.service._cache_lock:
            self.service._stats["held_since"].pop(id(taken), None)
        while taken:
            taken.pop().release()
        return False


def _slot(r: dict) -> dict:
    return {
        "subject": r.get("subject"),
        "attribute": r.get("attribute"),
        "value": r.get("value"),
        "valid_from": _iso(r.get("valid_from")),
        "valid_to": _iso(r.get("valid_to")),
        "source_message_id": r.get("source_message_id"),
    }


def _conflict(c: dict) -> dict:
    return {
        "older_id": c["older_id"], "newer_id": c["newer_id"],
        "older": c["older"], "newer": c["newer"],
        "older_at": _iso(c["older_at"]), "newer_at": _iso(c["newer_at"]),
        "kind": c.get("kind"), "detail": c.get("detail"),
        "confidence": c.get("confidence"),
    }


def _make_embedder(spec):
    if spec is None or spec == "none":
        return None
    if not isinstance(spec, str):
        return spec
    from .embed import HashingEmbedder, Model2VecEmbedder

    if spec == "model2vec":
        return Model2VecEmbedder()
    if spec == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown embedder {spec!r}: use none, model2vec or hashing")
