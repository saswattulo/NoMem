"""Optional vector retrieval. Embedding models only: never a generative model.

NoMem works without any of this. Pass an embedder to add a ``vector`` ranker
to hybrid retrieval:

    from nomem import NoMem
    from nomem.embed import Model2VecEmbedder
    mem = NoMem(embedder=Model2VecEmbedder())      # pip install nomem[embed]

Embedders:
- :class:`Model2VecEmbedder` — **recommended default.** Static embeddings
  distilled from a sentence transformer (``minishlab/potion-base-8M``,
  ~8M parameters, ~30 MB, CPU only, thousands of sentences per second).
- :class:`SentenceTransformerEmbedder` — any sentence-transformers model
  (e.g. ``BAAI/bge-small-en-v1.5``); stronger, heavier, slower.
- :class:`HashingEmbedder` — zero-dependency character n-gram hashing. Not a
  neural model; catches spelling variants and word-form overlap, useful
  offline and in tests.
- Subclass :class:`Embedder` and implement :meth:`encode` for anything else.

Vectors are stored with the messages. With SQLite (and Postgres without
pgvector) they are held in memory as one float32 matrix per scope; with
Postgres + pgvector the store runs the search itself (exact, in the database). Search is an exact cosine scan up to 200,000 vectors and an
approximate IVF index above that (pure numpy, see :mod:`nomem.ann`); set
``embedder.index_config = IndexConfig(...)`` to tune or turn it off.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import warnings
from abc import ABC, abstractmethod
from array import array
from typing import Optional

try:  # optional accelerator
    import numpy as _np
except ImportError:  # pragma: no cover - exercised only without numpy
    _np = None

from .ann import IndexConfig, VectorIndex
from .textnorm import clean


class Embedder(ABC):
    """Turns text into L2-normalised vectors and searches them.

    ``min_similarity`` drops weak matches: a hit must reach this cosine and
    at least ``relative_floor`` x the best hit's cosine, so an unrelated
    query returns nothing rather than the least-unrelated messages.
    """

    min_similarity: float = 0.1
    relative_floor: float = 0.5
    #: When vector search turns approximate; ``None`` = :class:`~nomem.ann.IndexConfig` defaults.
    index_config: Optional[IndexConfig] = None

    @abstractmethod
    def encode(self, texts: list[str]) -> list[list[float]]:
        ...

    # -- storage + search (shared by every embedder) ----------------------

    def _cache(self) -> dict:
        if not hasattr(self, "_mats"):
            self._mats: dict = {}
        return self._mats

    def _key(self, store, user_id: str, session_id: Optional[str]) -> tuple:
        # A per-store token rather than id(store): ids are reused once a store
        # is garbage-collected, which would serve one store's vectors to another.
        tok = getattr(store, "_nomem_vec_token", None)
        if tok is None:
            tok = next(_TOKENS)
            try:
                store._nomem_vec_token = tok
            except AttributeError:  # pragma: no cover - slotted custom store
                tok = id(store)
        return (tok, user_id, session_id)

    # Each stored vector is ``own + neighbour_weight * neighbours`` (both
    # L2-normalised first), where ``neighbours`` embeds the turns just before
    # and after. A short reply ("Three times a week!") then sits near a
    # question about the turn it answers. When a message arrives, the one
    # before it is re-embedded with its new next turn. 0 turns this off.
    neighbour_weight: float = 0.5

    def _mixed(self, own: list, near: Optional[list]) -> list[float]:
        own = _normalise(own)
        if near is None or not self.neighbour_weight:
            return own
        near = _normalise(near)
        return _normalise([a + self.neighbour_weight * b for a, b in zip(own, near)])

    def index(self, store, msg, user_id: str, session_id: str) -> None:
        mix = self.neighbour_weight and hasattr(store, "near_contents")
        prev = store.previous_id(user_id, session_id, msg.id) if mix else None
        if not mix:
            self._put(store, msg.id, user_id, session_id, _normalise(self.encode([msg.content])[0]))
            return
        _, _, before, _ = store.near_contents(msg.id)
        texts = [msg.content, before]
        if prev is not None:
            pm = store.get_messages([prev]).get(prev)
            _, _, pb, pn = store.near_contents(prev)
            texts += [pm.content, " ".join(t for t in (pb, pn) if t)]
        enc = self.encode(texts)
        self._put(store, msg.id, user_id, session_id, self._mixed(enc[0], enc[1] if before else None))
        if prev is not None:
            self._put(store, prev, user_id, session_id, self._mixed(enc[2], enc[3]), replace=True)

    def reindex(self, store, ids) -> None:
        """Re-embed ``ids`` from the messages as they stand (after a neighbour was deleted)."""
        for i in ids:
            got = store.near_contents(i) if hasattr(store, "near_contents") else None
            m = store.get_messages([i]).get(i)
            if got is None or m is None:
                continue
            u, sid, before, after = got
            near = " ".join(t for t in (before, after) if t)
            enc = self.encode([m.content, near] if near else [m.content])
            vec = self._mixed(enc[0], enc[1] if near else None)
            store.add_vector(i, u, sid, array("f", vec).tobytes(), commit=False)

    def _put(self, store, msg_id: int, user_id: str, session_id: str, vec: list,
             replace: bool = False) -> None:
        store.add_vector(msg_id, user_id, session_id, array("f", vec).tobytes(), commit=False)
        # Keep both cached views current: this session's and the user-wide
        # one (``session_id=None``) used by cross-session search.
        for sid in (session_id, None):
            entry = self._cache().get(self._key(store, user_id, sid))
            if entry is not None:
                self._cache_put(entry, msg_id, vec, replace)

    def _cache_put(self, entry: dict, msg_id: int, vec: list, replace: bool) -> None:
        if _np is None:
            if replace and msg_id in entry["ids"]:
                entry["rows"][entry["ids"].index(msg_id)] = vec
            else:
                entry["ids"].append(msg_id)
                entry["rows"].append(vec)
            entry["mat"] = None  # rebuilt lazily on next search
        elif entry["index"] is None:
            entry["index"] = VectorIndex(len(vec), self.index_config)
            entry["index"].add([msg_id], [vec])
        elif entry["index"].dim != len(vec):
            entry["skipped"] += 1
        elif not (replace and entry["index"].replace(msg_id, vec)):
            entry["index"].add([msg_id], [vec])

    def forget(self, store=None) -> None:
        """Drop cached vectors (all, or one store's) so the next search reloads them."""
        if store is None:
            self._cache().clear()
            return
        tok = getattr(store, "_nomem_vec_token", None)
        for key in [k for k in self._cache() if k[0] == tok]:
            del self._cache()[key]

    def vector_index(self, store, user_id: str, session_id: Optional[str]) -> Optional[VectorIndex]:
        """The loaded :class:`~nomem.ann.VectorIndex` for a scope (``None`` without numpy or vectors)."""
        if _np is None:
            return None
        entry = self._cache().get(self._key(store, user_id, session_id))
        return entry["index"] if entry else None

    def _load(self, store, user_id: str, session_id: Optional[str], dim: int) -> dict:
        """numpy path: read a scope's vectors into a VectorIndex (once)."""
        key = self._key(store, user_id, session_id)
        entry = self._cache().get(key)
        if entry is not None and (entry["index"] is None or entry["index"].dim == dim):
            return entry
        # Stream rows into the index in batches, so loading never holds more
        # than the matrix plus one batch (not a list of every blob as well).
        index = VectorIndex(dim, self.index_config)
        if hasattr(store, "count_vectors"):
            index.reserve(store.count_vectors(user_id, session_id))
        rows = (store.iter_vectors(user_id, session_id) if hasattr(store, "iter_vectors")
                else store.vectors(user_id, session_id))
        ids, blobs, skipped = [], [], 0
        for mid, blob in rows:
            if len(blob) != 4 * dim:
                skipped += 1
                continue
            ids.append(mid)
            blobs.append(blob)
            if len(ids) >= 8192:
                index.add(ids, _np.frombuffer(b"".join(blobs), dtype=_np.float32).reshape(len(ids), dim))
                ids, blobs = [], []
        if ids:
            index.add(ids, _np.frombuffer(b"".join(blobs), dtype=_np.float32).reshape(len(ids), dim))
        if index.n == 0:
            index = None
        if skipped:
            # Vectors from another embedder (a different size) can't be
            # compared with this one's; search the ones that can be.
            warnings.warn(
                f"{skipped} stored vectors are not {dim}-dimensional "
                "(written by a different embedder?) and are skipped; re-add those messages "
                "to index them again.", RuntimeWarning, stacklevel=4)
        entry = {"index": index, "skipped": skipped}
        self._cache()[key] = entry
        return entry

    def _matrix(self, store, user_id: str, session_id: Optional[str], dim: Optional[int] = None):
        """Pure-Python path (no numpy): rows as lists, brute-force scan."""
        key = self._key(store, user_id, session_id)
        entry = self._cache().get(key)
        if entry is None:
            ids, rows = [], []
            for mid, blob in store.vectors(user_id, session_id):
                ids.append(mid)
                rows.append(list(array("f", blob)))
            entry = {"ids": ids, "rows": rows, "mat": None, "dim": None}
            self._cache()[key] = entry
        if dim is not None and entry["dim"] != dim:
            entry["mat"] = None
        if entry["mat"] is None and entry["rows"]:
            dim = dim or len(entry["rows"][-1])
            keep = [j for j, r in enumerate(entry["rows"]) if len(r) == dim]
            if len(keep) < len(entry["rows"]):
                if not entry.get("warned"):
                    warnings.warn(
                        f"{len(entry['rows']) - len(keep)} stored vectors are not {dim}-dimensional "
                        "(written by a different embedder?) and are skipped; re-add those messages "
                        "to index them again.", RuntimeWarning, stacklevel=3)
                    entry["warned"] = True
            entry["mat_ids"] = [entry["ids"][j] for j in keep]
            entry["mat_rows"] = [entry["rows"][j] for j in keep]
            entry["mat"] = True
            entry["dim"] = dim
        return entry

    def similar(self, store, user_id: str, session_id: Optional[str], text: str, k: int,
                exact: bool = False) -> list[tuple[int, float]]:
        """``(message_id, cosine)`` for the ``k`` nearest stored messages.

        Large scopes are searched through an approximate (IVF) index; pass
        ``exact=True`` to force a full scan (see :class:`~nomem.ann.IndexConfig`).
        """
        if k <= 0:
            return []
        q = _normalise(self.encode([text])[0])
        if getattr(store, "native_vector_search", False):
            # The store searches its own vectors (Postgres + pgvector).
            return store.vector_scored(user_id, session_id, q, k)
        if _np is not None:
            index = self._load(store, user_id, session_id, len(q))["index"]
            return index.search(q, k, exact=exact) if index is not None else []
        entry = self._matrix(store, user_id, session_id, len(q))
        ids = entry.get("mat_ids") or []
        if not ids:
            return []
        sims = [sum(a * b for a, b in zip(row, q)) for row in entry["mat_rows"]]
        sims = [x if x == x else -1.0 for x in sims]
        top = sorted(range(len(sims)), key=lambda i: -sims[i])[:k]
        return [(ids[i], float(sims[i])) for i in top]

    def search(self, store, user_id: str, session_id: Optional[str], query: str, k: int) -> list[int]:
        return [i for i, _ in self.search_scored(store, user_id, session_id, query, k)]

    def search_scored(self, store, user_id: str, session_id: Optional[str], query: str, k: int) -> list[tuple[int, float]]:
        """Like :meth:`similar`, minus weak matches (see ``min_similarity``)."""
        top = self.similar(store, user_id, session_id, query, k)
        if not top:
            return []
        floor = max(self.min_similarity, self.relative_floor * top[0][1])
        return [(i, s) for i, s in top if s >= floor]


_TOKENS = itertools.count(1)


def _normalise(v) -> list[float]:
    v = [float(x) for x in v]
    v = [x if math.isfinite(x) else 0.0 for x in v]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class HashingEmbedder(Embedder):
    """Character n-gram feature hashing (no model, no dependency).

    Each word contributes its character 3- to 5-grams (with boundary marks)
    hashed into ``dim`` buckets with a sign bit; the vector is L2-normalised.
    """

    def __init__(self, dim: int = 512, ngrams: tuple = (3, 4, 5), index: Optional[IndexConfig] = None):
        self.dim = dim
        self.index_config = index
        self.ngrams = ngrams

    def encode(self, texts: list[str]) -> list[list[float]]:
        from .annotate import content_terms

        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in content_terms(t):
                w = f"<{w}>"
                for n in self.ngrams:
                    for i in range(max(1, len(w) - n + 1)):
                        h = int.from_bytes(hashlib.blake2b(w[i:i + n].encode(), digest_size=4).digest(), "big")
                        v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
            out.append(v)
        return out


class Model2VecEmbedder(Embedder):
    """Static Model2Vec embeddings (``pip install nomem[embed]``).

    Default model ``minishlab/potion-base-8M``: small, CPU-only, and fast
    enough to embed every message on write. The model downloads once from the
    Hugging Face Hub; pass a local path to run fully offline.
    """

    def __init__(self, model: str = "minishlab/potion-base-8M", index: Optional[IndexConfig] = None):
        from model2vec import StaticModel  # lazy: keeps the core dependency-free

        self.index_config = index
        self.model_name = model
        self._model = StaticModel.from_pretrained(model)

    def encode(self, texts: list[str]) -> list[list[float]]:
        # NFKC and no zero-width characters: "Berl\u200bin" embeds as "Berlin".
        return [list(map(float, v)) for v in self._model.encode([clean(t) for t in texts])]


class SentenceTransformerEmbedder(Embedder):
    """Any sentence-transformers encoder (``pip install sentence-transformers``)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", index: Optional[IndexConfig] = None, **kwargs):
        from sentence_transformers import SentenceTransformer  # lazy

        self.index_config = index
        self.model_name = model
        self._model = SentenceTransformer(model, **kwargs)

    def encode(self, texts: list[str]) -> list[list[float]]:
        texts = [clean(t) for t in texts]
        return [list(map(float, v)) for v in self._model.encode(texts, normalize_embeddings=True)]


def default_embedder() -> Optional[Embedder]:
    """Model2Vec if installed, else ``None`` (NoMem stays model-free)."""
    try:
        return Model2VecEmbedder()
    except Exception:
        return None
