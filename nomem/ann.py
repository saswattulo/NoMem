"""Vector index for large memory stores: exact below a size, IVF above it.

Pure numpy, no new dependency and no model: an inverted-file (IVF) index
clusters the stored vectors with k-means and, at query time, scores only the
vectors in the ``nprobe`` clusters closest to the query, then reranks them by
exact cosine. Below ``threshold`` vectors (and whenever numpy is missing) the
index is a plain brute-force scan, which is both exact and fast at that size.

How the index stays current as messages arrive:

- every new vector is appended to a contiguous float32 matrix (amortised
  O(1), no rebuild); building the IVF index sorts that matrix by cluster in
  place, so each probed cluster is one contiguous slice and the index costs
  no second copy of the vectors;
- vectors added since the last IVF build sit in a small *tail* that every
  query scans exactly, so a new message is searchable immediately;
- when the tail outgrows ``rebuild_ratio`` x the indexed size, the next query
  folds it in: the existing centroids are kept and only the new vectors are
  assigned (cheap); the centroids are retrained only after the collection has
  grown ``retrain_growth`` times since they were trained.

Recall versus exact search is measured by ``benchmarks/scale_bench.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

try:
    import numpy as np
except ImportError:  # pragma: no cover - the embedder falls back to pure Python
    np = None


@dataclass
class IndexConfig:
    """When and how the vector ranker switches from exact to approximate search.

    ``threshold``: vectors needed before an IVF index is built (exact below).
    ``nlist``: clusters; ``None`` = ``sqrt(n)``, clamped to [16, 4096].
    ``nprobe``: clusters scanned per query; ``None`` = ``max(8, nlist // 8)``,
    which keeps recall@10 against exact search at about 0.97-0.98 on
    LongMemEval text embedded with potion-base-8M (see ``docs/scaling.md``).

    Why 200,000: an exact numpy scan of 100,000 256-d vectors takes ~2 ms,
    which is already a small part of a query; IVF is ~2x faster at 200k and
    ~2.5-5x at 1M, at a small recall cost.
    ``mode``: ``"auto"`` (IVF at or above ``threshold``), ``"exact"`` (always
    brute force) or ``"ivf"`` (IVF whenever there are enough vectors to cluster).
    """

    threshold: int = 200_000
    nlist: Optional[int] = None
    nprobe: Optional[int] = None
    mode: str = "auto"
    train_sample: int = 64          # training points per cluster (k-means sample)
    train_iters: int = 12
    rebuild_ratio: float = 0.1      # fold the tail in once it reaches 10% of the index
    retrain_growth: float = 2.0     # retrain centroids after the index doubles
    seed: int = 0

    def __post_init__(self):
        if self.mode not in ("auto", "exact", "ivf"):
            raise ValueError(f"mode must be 'auto', 'exact' or 'ivf', got {self.mode!r}")
        if self.threshold < 0:
            raise ValueError(f"threshold must be >= 0, got {self.threshold}")
        for name in ("nlist", "nprobe"):
            v = getattr(self, name)
            if v is not None and v < 1:
                raise ValueError(f"{name} must be >= 1, got {v}")


class VectorIndex:
    """One scope's vectors (a session, or every session of a user)."""

    def __init__(self, dim: int, config: Optional[IndexConfig] = None):
        if np is None:  # pragma: no cover
            raise ImportError("VectorIndex needs numpy")
        self.dim = dim
        self.config = config or IndexConfig()
        self._mat = np.empty((0, dim), dtype=np.float32)
        self._ids = np.empty(0, dtype=np.int64)
        self.n = 0
        # IVF state: rows [0, _indexed) are clustered; rows past it are the tail.
        self._centroids = None
        self._offsets = None   # cluster c owns rows _offsets[c]:_offsets[c + 1]
        self._indexed = 0
        self._trained_at = 0
        self.builds = 0        # how many times clusters were (re)assigned
        self.trains = 0        # how many times centroids were trained

    # -- writing ----------------------------------------------------------

    def reserve(self, total: int) -> None:
        """Pre-size for ``total`` vectors (avoids grow-and-copy while loading)."""
        if total > len(self._mat):
            self._resize(total)

    def _reserve(self, extra: int) -> None:
        need = self.n + extra
        if need <= len(self._mat):
            return
        self._resize(max(need, int(len(self._mat) * 1.5) + 1024))

    def _resize(self, cap: int) -> None:
        mat = np.empty((cap, self.dim), dtype=np.float32)
        mat[: self.n] = self._mat[: self.n]
        ids = np.empty(cap, dtype=np.int64)
        ids[: self.n] = self._ids[: self.n]
        self._mat, self._ids = mat, ids

    def add(self, ids, vecs) -> None:
        """Append vectors (rows already L2-normalised) with their message ids."""
        vecs = np.nan_to_num(np.asarray(vecs, dtype=np.float32).reshape(-1, self.dim),
                             nan=0.0, posinf=0.0, neginf=0.0)
        if not len(vecs):
            return
        self._reserve(len(vecs))
        self._mat[self.n: self.n + len(vecs)] = vecs
        self._ids[self.n: self.n + len(vecs)] = np.asarray(ids, dtype=np.int64)
        self.n += len(vecs)

    def replace(self, msg_id: int, vec) -> bool:
        """Overwrite one message's vector in place; False if it isn't indexed.

        The row keeps its IVF cluster until the next rebuild, so a replaced
        vector may be probed from a slightly wrong cluster in the meantime.
        """
        rows = np.nonzero(self._ids[: self.n] == msg_id)[0]
        if not len(rows):
            return False
        v = np.nan_to_num(np.asarray(vec, dtype=np.float32).reshape(self.dim), nan=0.0, posinf=0.0, neginf=0.0)
        self._mat[rows[-1]] = v
        return True

    # -- reading ----------------------------------------------------------

    @property
    def ids(self):
        return self._ids[: self.n]

    @property
    def matrix(self):
        return self._mat[: self.n]

    def nbytes(self) -> int:
        """Memory held by vectors, ids and the IVF structure."""
        b = self._mat.nbytes + self._ids.nbytes
        for a in (self._centroids, self._offsets):
            if a is not None:
                b += a.nbytes
        return b

    def uses_ivf(self) -> bool:
        c = self.config
        if c.mode == "exact":
            return False
        if c.mode == "ivf":
            return self.n >= 2 * 16
        return self.n >= c.threshold

    def search(self, q, k: int, exact: bool = False) -> list[tuple[int, float]]:
        """``(message_id, cosine)`` for the ``k`` best matches, best first."""
        if k <= 0 or self.n == 0:
            return []
        q = np.asarray(q, dtype=np.float32).reshape(self.dim)
        if exact or not self.uses_ivf():
            sims, rows = self.matrix @ q, None
        else:
            self._refresh()
            sims, rows = self._search_ivf(q, k)
        sims = np.nan_to_num(sims, nan=-1.0)
        k = min(k, len(sims))
        if k == 0:
            return []
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top], kind="stable")]
        rows_out = top if rows is None else rows[top]
        return list(zip(self._ids[rows_out].tolist(), sims[top].astype(float).tolist()))

    # -- IVF --------------------------------------------------------------

    def _nlist(self, n: int) -> int:
        if self.config.nlist:
            return min(self.config.nlist, max(1, n // 2))
        return int(min(4096, max(16, round(math.sqrt(n)))))

    def _nprobe(self, nlist: int) -> int:
        p = self.config.nprobe or max(8, nlist // 8)
        return min(p, nlist)

    def _refresh(self) -> None:
        tail = self.n - self._indexed
        if self._centroids is not None and tail <= self.config.rebuild_ratio * max(self._indexed, 1):
            return
        if self._centroids is None or self.n >= self.config.retrain_growth * self._trained_at:
            self._train()
        self._assign()

    def _train(self) -> None:
        c = self.config
        n = self.n
        nlist = self._nlist(n)
        rng = np.random.default_rng(c.seed)
        m = min(n, nlist * c.train_sample)
        sample = self.matrix[rng.choice(n, size=m, replace=False)] if m < n else self.matrix
        cent = sample[rng.choice(len(sample), size=nlist, replace=False)].copy()
        for _ in range(c.train_iters):
            lab = _nearest(sample, cent)
            sums = np.zeros_like(cent)
            np.add.at(sums, lab, sample)
            counts = np.bincount(lab, minlength=nlist)
            empty = counts == 0
            if empty.any():  # re-seed empty clusters on random points
                sums[empty] = sample[rng.choice(len(sample), size=int(empty.sum()))]
                counts[empty] = 1
            cent = sums / counts[:, None]
            cent /= np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-12)
        self._centroids = cent.astype(np.float32)
        self._trained_at = n
        self.trains += 1

    def _assign(self) -> None:
        # Group the rows by cluster *in place*, so a probed cluster is one
        # contiguous slice (a fast BLAS matmul, no gather copy).
        lab = _nearest(self.matrix, self._centroids)
        order = np.argsort(lab, kind="stable")
        self._mat[: self.n] = self._mat[order]
        self._ids[: self.n] = self._ids[order]
        counts = np.bincount(lab, minlength=len(self._centroids))
        self._offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self._indexed = self.n
        self.builds += 1

    def _search_ivf(self, q, k: int):
        cent = self._centroids
        nprobe = self._nprobe(len(cent))
        probe = np.argpartition(-(cent @ q), nprobe - 1)[:nprobe]
        spans = [(int(self._offsets[c]), int(self._offsets[c + 1])) for c in probe]
        if self._indexed < self.n:
            spans.append((self._indexed, self.n))
        spans = [(a, b) for a, b in spans if b > a]
        if not spans:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int64)
        sims = np.concatenate([self._mat[a:b] @ q for a, b in spans])
        rows = np.concatenate([np.arange(a, b) for a, b in spans])
        return sims, rows


def _nearest(x, cent, chunk: int = 16384):
    """Index of the highest-cosine centroid for each row of ``x``."""
    out = np.empty(len(x), dtype=np.int64)
    for i in range(0, len(x), chunk):
        out[i: i + chunk] = np.argmax(x[i: i + chunk] @ cent.T, axis=1)
    return out
