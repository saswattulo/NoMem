"""Hybrid, LLM-free archival retrieval.

Several cheap rankers each propose candidates; Reciprocal Rank Fusion merges
them; a light prior (importance, recency, repetition) re-orders the fused
list; near-duplicates are collapsed. Every step is deterministic and every
candidate carries the reasons it was picked, so ``explain()`` can show why.

Rankers:
- ``keyword``  SQLite FTS5 BM25 (always on when FTS5 is available)
- ``entity``   messages sharing the query's named entities, rarest first
- ``time``     messages sent in, or talking about, a time range in the query
- ``vector``   cosine similarity, when an :class:`~nomem.embed.Embedder` is set
- ``context``  the turns either side of a strong hit (an answer often sits
               next to the turn that shares the question's words)
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

from . import annotate as A
from . import temporal as T
from .models import Message


FUSIONS = ("score", "rrf")


@dataclass
class RetrievalConfig:
    """Knobs for :class:`Retriever`. Defaults are what the benchmarks back.

    ``RetrievalConfig.legacy()`` gives NoMem 0.2's rank-only fusion.
    """

    pool: int = 100                # candidates taken from each ranker
    # How ranker results are merged:
    # "score" - keyword and vector add their scores (BM25 relative to the
    #           query's best hit, squared; raw cosine), so a turn that is
    #           strong on one ranker isn't outvoted by one that is merely
    #           listed by several. Rank-only rankers (entity, time, slot) add
    #           ``weight * (rrf_k+1)/(rrf_k+rank+1)``: worth ``weight`` at #1.
    # "rrf"   - Reciprocal Rank Fusion over every ranker (rank only).
    fusion: str = "score"
    rrf_k: int = 60                # Cormack et al. 2009
    keyword_power: float = 2.0     # BM25 share is raised to this power ("score")
    weights: dict = field(default_factory=lambda: {
        "keyword": 1.0, "entity": 0.5, "time": 0.5, "vector": 1.0, "context": 0.35, "slot": 0.5,
        "near": 0.95,
    })
    importance_weight: float = 0.3  # final *= (1 - w/2 + w * importance)
    recency_half_life_days: Optional[float] = None  # None = no recency prior
    # Long turns (pasted documents, an assistant's 3,000-character answer)
    # match many query words by sheer size. Above ``length_pivot`` characters
    # a hit's score is multiplied by (pivot / length) ** length_penalty.
    length_penalty: float = 0.3
    length_pivot: int = 400
    near_dup_bits: int = 3         # SimHash Hamming distance treated as a near-duplicate
    context_span: int = 1          # neighbours either side of a top hit
    context_seeds: int = 5         # how many top hits get neighbours
    # Only lift a neighbour said in the same role as the hit (two people
    # talking, both stored as "user"): an assistant's reply to a user's turn
    # is usually advice about it, not more of the user's own facts.
    context_same_role: bool = True
    # A question about what the assistant itself said ("the hotel you
    # recommended", "remind me ...", "in our last chat"; see
    # ``annotate.asks_about_assistant``) has its answer in an assistant turn,
    # often a long one the length penalty holds back. For such a question,
    # assistant turns' scores are multiplied by ``assistant_cue_boost``, and
    # the reply next to a matching user turn is lifted as its neighbour even
    # under ``context_same_role``. 1.0 turns this off.
    assistant_cue_boost: float = 1.6
    # A question that asks for a time ("When did ...", "What year ...") is
    # usually answered by a turn that names one ("yesterday", "last May",
    # "in 2019"; see ``nomem.temporal``). For such a question, turns with a
    # time expression have their scores multiplied by ``when_time_boost``.
    # 1.0 turns this off.
    when_time_boost: float = 2.0
    # A question that names a date ("What did Sam do on 4 December 2023?",
    # "Which hobby did Dave pick up in October 2023?") is usually answered by
    # a turn said in that time, or naming it. For such a question (one that
    # doesn't ask "when"), those turns' scores are multiplied by
    # ``time_match_boost``. The ``time`` ranker only lists them by recency,
    # which barely moves them. 1.0 turns this off.
    time_match_boost: float = 1.5
    entity_max_df: float = 0.02    # ignore entities in more than this share of messages
    max_query_terms: int = 64      # longest distinct query words sent to the keyword index

    def __post_init__(self):
        if self.fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, got {self.fusion!r}")
        if self.pool < 1:
            raise ValueError(f"pool must be >= 1, got {self.pool}")
        if self.rrf_k < 0:
            raise ValueError(f"rrf_k must be >= 0, got {self.rrf_k}")
        bad = {k: v for k, v in self.weights.items() if not (isinstance(v, (int, float)) and v >= 0)}
        if bad:
            raise ValueError(f"ranker weights must be numbers >= 0, got {bad}")
        if self.length_penalty < 0 or self.length_pivot < 1:
            raise ValueError("length_penalty must be >= 0 and length_pivot >= 1")
        if not self.time_match_boost > 0:
            raise ValueError(f"time_match_boost must be > 0, got {self.time_match_boost}")
        if not self.when_time_boost > 0:
            raise ValueError(f"when_time_boost must be > 0, got {self.when_time_boost}")
        if not self.assistant_cue_boost > 0:
            raise ValueError(f"assistant_cue_boost must be > 0, got {self.assistant_cue_boost}")

    @classmethod
    def legacy(cls, **overrides) -> "RetrievalConfig":
        """NoMem 0.2 retrieval: RRF over ranks, no length penalty or assistant cue, any-role neighbours."""
        base = dict(
            fusion="rrf", length_penalty=0.0, context_same_role=False, assistant_cue_boost=1.0,
            when_time_boost=1.0, time_match_boost=1.0,
            weights={"keyword": 1.0, "entity": 0.5, "time": 0.5, "vector": 0.15, "context": 0.2, "slot": 0.5},
        )
        return cls(**(base | overrides))


@dataclass
class Hit:
    message: Message
    score: float
    reasons: list[str]


_OWN = object()  # "this retriever's own session" (``None`` means every session)


class Retriever:
    """Hybrid search over one user's messages.

    Searches ``session_id`` by default; each call can pass ``session=None`` to
    search every session of the user (cross-session recall), or another
    session id. Context neighbours always stay inside the hit's own session.
    """

    def __init__(self, store, user_id: str, session_id: str,
                 config: Optional[RetrievalConfig] = None, embedder=None, reranker=None):
        self.store = store
        self.reranker = reranker
        self.user_id = user_id
        self.session_id = session_id
        self.config = config or RetrievalConfig()
        self.embedder = embedder

    # ------------------------------------------------------------------
    def rank_lists(self, query: str, now: float, session=_OWN) -> dict[str, list[int]]:
        return {name: [i for i, _ in lst] for name, lst in self.scored_lists(query, now, session).items()}

    def scored_lists(self, query: str, now: float,
                     session=_OWN) -> dict[str, list[tuple[int, Optional[float]]]]:
        """Each ranker's candidates, best first, with its raw score (None = rank only)."""
        sid = self.session_id if session is _OWN else session
        c, s, u = self.config, self.store, self.user_id
        lists: dict[str, list] = {}
        w = c.weights
        lists.update(self._word_lists(query, sid))
        if w.get("entity"):
            ents = A.entities(query)
            if ents:
                max_df = max(3, int(c.entity_max_df * s.count_messages(u, sid)))
                lists["entity"] = [(i, None) for i in s.entity_ranked(u, sid, ents, c.pool, max_df)]
        if w.get("time"):
            ranges = A.parse_times(query, now)
            if ranges:
                lists["time"] = [(i, None) for i in s.time_ranked(u, sid, ranges, c.pool)]
        if w.get("slot"):
            sl = slot_matches(s, u, query)
            src = [r["source_message_id"] for r in sl if r["source_message_id"]]
            if src:
                # Slots are per user; a session-scoped search only points
                # at source messages that belong to that session.
                ok = s.in_session(u, sid, src)
                lists["slot"] = [(i, None) for i in dict.fromkeys(src) if i in ok][: c.pool]
        if w.get("vector") and self.embedder is not None:
            try:
                lists["vector"] = self.embedder.search_scored(s, u, sid, query, c.pool)
            except Exception as e:  # degrade to the other rankers rather than fail the read
                warnings.warn(f"vector ranker skipped, embedder failed: {e!r}", RuntimeWarning, stacklevel=3)
        return {name: lst for name, lst in lists.items() if lst}

    def _word_lists(self, query: str, sid) -> dict[str, list]:
        """BM25 over each turn's own words (``keyword``) and its neighbours' (``near``)."""
        c, s, u = self.config, self.store, self.user_id
        out = {}
        if c.weights.get("keyword"):
            out["keyword"] = s.fts_scored(u, sid, query, c.pool, c.max_query_terms)
        if c.weights.get("near"):
            out["near"] = s.near_scored(u, sid, query, c.pool, c.max_query_terms)
        return out

    def search(self, query: str, k: int, now: float, session=_OWN) -> list[Hit]:
        """The best ``k`` messages for ``query``: fuse the rankers, adjust, de-duplicate."""
        if k <= 0 or not query or not query.strip():
            return []
        c = self.config
        sid = self.session_id if session is _OWN else session
        scored = self.scored_lists(query, now, sid)
        lists = {name: [i for i, _ in lst] for name, lst in scored.items()}
        if c.fusion == "rrf":
            fused = _fuse(lists, c.weights, c.rrf_k, scores=True)
        else:
            fused = _fuse_scores(scored, c.weights, c.rrf_k, c.keyword_power)
        if not fused:
            return []
        cue = c.assistant_cue_boost != 1.0 and A.asks_about_assistant(query)
        when = c.when_time_boost != 1.0 and T.asks_when(query)
        if c.weights.get("context", 0) and c.context_span > 0:
            fused, lists["context"] = self._add_neighbours(fused, sid, cue)
        ids = [i for i, _ in fused]
        msgs = self.store.get_messages(ids)
        ann = self.store.annotations(ids)
        timed = self.store.timed_ids(ids) if when else set()
        named = self._in_named_time(query, now, ids, when)
        boost = {i: c.time_match_boost for i in named}
        scored_ids = sorted(
            ((self._adjust(base, msgs[i], ann.get(i, {}), now, cue, when and i in timed) * boost.get(i, 1.0), i)
             for i, base in fused if i in msgs),
            key=lambda t: (-t[0], -t[1]),
        )
        return self._finish(query, self._dedupe, (scored_ids, msgs, ann, _reasons(lists, named)), k)

    def _finish(self, query: str, dedupe, args: tuple, k: int) -> list[Hit]:
        """De-duplicate down to ``k`` hits, or to the reranker's depth and rerank."""
        if self.reranker is None:
            return dedupe(*args, k)
        hits = dedupe(*args, max(k, self.reranker.depth))
        try:
            return self.reranker.rerank(query, hits)[:k]
        except Exception as e:  # keep the first-pass order rather than fail the read
            warnings.warn(f"reranker skipped: {e!r}", RuntimeWarning, stacklevel=4)
            return hits[:k]

    def _in_named_time(self, query: str, now: float, ids: list[int], when: bool) -> set[int]:
        """Candidates said in, or naming, a date the question spells out.

        Only for questions that don't ask "when", and only spelled-out dates
        ("October 2023"): a relative one ("last month") is better left to the
        ``time`` ranker. Their scores get ``time_match_boost``.
        """
        if self.config.time_match_boost == 1.0 or when:
            return set()
        ranges = list(dict.fromkeys((t.t_start, t.t_end) for t in T.find(query, now) if not t.relative))
        return self.store.in_time_ranges(ids, ranges) if ranges else set()

    def _add_neighbours(self, fused: list[tuple[int, float]], sid,
                        cue: bool) -> tuple[list[tuple[int, float]], list[int]]:
        """Give each top hit's neighbouring turns a share of its score.

        An answer often sits right after the turn that shares the question's
        words. A neighbour gains a share of the hit's score but never a rank
        of its own, so one with no evidence of its own can't outrank the hit
        that found it. Returns the re-sorted scores and the neighbours added.
        """
        c = self.config
        cw = c.weights["context"]
        seeds = fused[: c.context_seeds]
        nb = self.store.neighbors(self.user_id, sid, [i for i, _ in seeds], c.context_span)
        roles = {}
        if c.context_same_role:
            allj = [i for i, _ in seeds] + [j for v in nb.values() for j in v]
            roles = {m.id: m.role for m in self.store.get_messages(allj).values()}
        acc = dict(fused)
        added: list[int] = []
        for i, sc in seeds:
            for j in nb.get(i, []):
                if c.context_same_role and roles.get(j) != roles.get(i) \
                        and not (cue and roles.get(j) == "assistant"):
                    continue
                acc[j] = acc.get(j, 0.0) + cw * sc
                if j not in added:
                    added.append(j)
        return sorted(acc.items(), key=lambda t: (-t[1], -t[0])), added

    def _adjust(self, base: float, m: Message, ann: dict, now: float, cue: bool, timed: bool) -> float:
        """A fused score after importance, length, cue, time-question and recency adjustments."""
        c = self.config
        imp = ann.get("importance", 0.5)
        score = base * (1 - c.importance_weight / 2 + c.importance_weight * imp)
        n = len(m.content)
        if c.length_penalty and n > c.length_pivot:
            score *= (c.length_pivot / n) ** c.length_penalty
        if cue and m.role == "assistant":
            score *= c.assistant_cue_boost
        if timed:
            score *= c.when_time_boost
        if c.recency_half_life_days:
            age_days = max(0.0, (now - m.created_at) / 86400)
            score *= 0.5 + 0.5 * math.exp(-math.log(2) * age_days / c.recency_half_life_days)
        return score

    def _dedupe(self, scored: list[tuple[float, int]], msgs: dict, ann: dict,
                reasons: dict[int, list[str]], k: int) -> list[Hit]:
        """Collapse exact and near duplicates, best first, up to ``k`` hits.

        The best-scored copy is kept and notes how many times it was said:
        repetition is a signal, not noise.
        """
        hits: list[Hit] = []
        kept: list[tuple[Optional[str], Optional[int], Hit]] = []
        for score, i in scored:
            a = ann.get(i, {})
            h, sh = a.get("norm_hash"), a.get("simhash")
            dup = next((hit for kh, ksh, hit in kept if self._same(h, sh, kh, ksh)), None)
            if dup is not None:
                dup.reasons.append(f"repeats #{i}")
                continue
            hit = Hit(msgs[i], score, reasons.get(i, []))
            hits.append(hit)
            kept.append((h, sh, hit))
            if len(hits) >= k:
                break
        return hits

    def _same(self, h, sh, kh, ksh) -> bool:
        """Two messages are copies: same normalised text, or near-identical simhash.

        The keys of a message with no words are never a match: stores written
        before 0.7 gave every non-Latin message those same keys.
        """
        if h == A.EMPTY_HASH or kh == A.EMPTY_HASH:
            return False
        if h and h == kh:
            return True
        return sh is not None and ksh is not None and A.hamming(sh, ksh) <= self.config.near_dup_bits


def _reasons(lists: dict[str, list[int]], named: set[int] = frozenset()) -> dict[int, list[str]]:
    """Each message's ranks in the ranker lists, e.g. ``["keyword#1", "entity#3"]``,
    plus ``in-named-time`` for messages in a date the question named."""
    reasons: dict[int, list[str]] = {}
    for name, lst in lists.items():
        for rank, i in enumerate(lst):
            reasons.setdefault(i, []).append(f"{name}#{rank + 1}")
    for i in named:
        reasons.setdefault(i, []).append("in-named-time")
    return reasons


# Words in a question that point at a slot attribute.
SLOT_SYNONYMS = {
    "name": {"name", "called"},
    "age": {"age", "old", "birthday"},
    "location": {"live", "lives", "location", "city", "based", "moved"},
    "job": {"job", "work", "occupation", "profession", "career", "living"},
    "employer": {"work", "employer", "company", "job"},
    "diet": {"diet", "eat", "vegetarian", "vegan", "food"},
    "allergy": {"allergy", "allergic", "allergies"},
    "intolerance": {"intolerant", "intolerance", "intolerances", "allergy", "allergies", "diet"},
    "medication": {"medication", "medications", "medicine", "meds", "pills", "prescription", "take"},
    "accessibility": {"accessibility", "wheelchair", "disability", "access", "hearing", "sight"},
    "relationship": {"single", "married", "engaged", "relationship", "partner", "divorced"},
    "likes": {"like", "likes", "love", "enjoy", "favorite", "favourite", "prefer"},
    "dislikes": {"dislike", "hate", "avoid"},
}


@lru_cache(maxsize=8192)
def _value_terms(value: str) -> frozenset:
    """Content terms of a slot value (cached: every query checks every slot)."""
    return frozenset(A.content_terms(value))


def slot_matches(store, user_id: str, query: str, include_history: bool = True) -> list[dict]:
    """Slot rows a query asks about: by attribute name/synonym or by value.

    Current values come first, then superseded ones (newest first), so a
    question about "where do I live" surfaces the latest answer and, behind
    it, the history that explains it.
    """
    terms = set(A.content_terms(query)) | {w.lower() for w in A.words(query)}
    rows = store.slot_history(user_id) if include_history else store.current_slots(user_id)
    # Whose facts? A named subject in the question wins; otherwise "my/I"
    # means the user; otherwise any subject.
    subjects = {r["subject"] for r in rows}
    named = {sub for sub in subjects if sub.lower() in terms}
    if named:
        rows = [r for r in rows if r["subject"] in named]
    elif terms & {"i", "my", "me", "i'm", "mine"} and "user" in subjects:
        rows = [r for r in rows if r["subject"] == "user"]
    out = []
    for r in rows:
        attr = r["attribute"]
        names = SLOT_SYNONYMS.get(attr, set()) | set(attr.split("_"))
        value_terms = _value_terms(r["value"])
        if (names & terms) or (value_terms and value_terms <= terms):
            out.append(r)
    out.sort(key=lambda r: (r["valid_to"] is not None, -(r["valid_from"] or 0)))
    return out


def _fuse(lists: dict[str, list[int]], weights: dict, rrf_k: int, scores: bool = False):
    acc: dict[int, float] = {}
    for name, lst in lists.items():
        w = weights.get(name, 1.0)
        for rank, i in enumerate(lst):
            acc[i] = acc.get(i, 0.0) + w / (rrf_k + rank + 1)
    order = sorted(acc.items(), key=lambda t: (-t[1], -t[0]))
    return order if scores else [i for i, _ in order]


def _fuse_scores(scored: dict[str, list], weights: dict, rrf_k: int,
                 keyword_power: float = 2.0) -> list[tuple[int, float]]:
    """Score fusion (see ``RetrievalConfig.fusion``), best first.

    - keyword: ``(bm25 / best bm25) ** keyword_power``, so the query's top
      keyword hit is worth 1 and weaker ones fall off quickly. BM25 has no
      fixed scale, hence the per-query normalisation.
    - vector: the cosine itself, clipped to [0, 1]. It already has a fixed
      scale, so a weak semantic match stays weak even when it is the best.
    - anything else (rank only): ``(rrf_k + 1) / (rrf_k + rank + 1)``.

    Each is multiplied by its weight; the sum is divided by ``rrf_k + 1`` so
    scores sit on RRF's scale and the importance/recency priors weigh the
    same under either fusion.
    """
    acc: dict[int, float] = {}
    for name, lst in scored.items():
        w = weights.get(name, 1.0)
        if not lst or not w:
            continue
        if name in ("keyword", "near") and lst[0][1] is not None:
            # Neighbour words are scaled by the best *direct* keyword match
            # when there is one, so a turn found only through its neighbour
            # stays below a turn that says the words itself (with weight < 1).
            ref = scored.get("keyword") if name == "near" else None
            top = max(ref[0][1] if ref and ref[0][1] is not None else lst[0][1], 1e-9)
            vals = [(i, w * min(1.0, max(0.0, s) / top) ** keyword_power) for i, s in lst]
        elif name == "vector" and lst[0][1] is not None:
            vals = [(i, w * min(1.0, max(0.0, s))) for i, s in lst]
        else:
            vals = [(i, w * (rrf_k + 1) / (rrf_k + r + 1)) for r, (i, _) in enumerate(lst)]
        for i, v in vals:
            if v == v:  # NaN never enters a score
                acc[i] = acc.get(i, 0.0) + v
    scale = 1.0 / (rrf_k + 1)
    return sorted(((i, v * scale) for i, v in acc.items()), key=lambda t: (-t[1], -t[0]))
