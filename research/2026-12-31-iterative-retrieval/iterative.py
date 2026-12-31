"""Research-only query expansion wrapper. No changes to NoMem runtime."""
from collections import defaultdict
from math import log
from nomem import annotate as A, textnorm as T
from nomem.retrieval import Hit, _OWN

MODES = ("baseline", "entity2", "hybrid2", "hybrid3")

def terms(text):
    return set(T.TOKEN.findall(T.fold(text)))

class BridgeIndex:
    """Per-fixture inverted word index; not a production-scale index."""
    def __init__(self, messages):
        self.postings = defaultdict(set)
        self.phrases = {}
        self.n = len(messages)
        for m in messages:
            # Speaker prefixes are not useful as new bridges.
            body = m.content
            self.phrases[m.id] = (A.entities(body), A.keyphrases(body, limit=12))
            for w in terms(body):
                self.postings[w].add(m.id)

    def select(self, frontier, query_words, visited, hybrid, limit=2):
        ranked = {}
        for rank, h in enumerate(frontier[:8]):
            es, ps = self.phrases.get(h.message.id, ([], []))
            candidates = [(e, 1.25) for e in es]
            if hybrid:
                candidates += [(p, 1.0) for p in ps]
            for term, boost in candidates:
                ws = terms(term)
                if not ws or ws <= query_words or term in visited:
                    continue
                if not any(len(w) >= 3 and w not in A.STOPWORDS and not w.isdigit() for w in ws):
                    continue
                ids = set.intersection(*(self.postings[w] for w in ws))
                # A bridge should be attested in another turn, but not ubiquitous.
                if len(ids) < 2 or len(ids) > max(3, int(self.n * .20)):
                    continue
                novelty = len(ws - query_words) / len(ws)
                score = boost * novelty * log(1 + self.n / len(ids)) / (1 + .18 * rank)
                candidate = (score, -rank, term, h.message.id, ids)
                if term not in ranked or candidate[:2] > ranked[term][:2]:
                    ranked[term] = candidate
        chosen = []
        for _, _, term, parent, ids in sorted(ranked.values(), key=lambda x: (-x[0], -x[1], x[2], x[3])):
            ws = terms(term)
            # Avoid duplicate/overlapping search terms consuming the fan-out.
            if any(ws <= terms(t) or terms(t) <= ws for t, _, _ in chosen):
                continue
            chosen.append((term, parent, ids))
            if len(chosen) >= limit:
                break
        return chosen

class IterativeSearch:
    """Bounded search using the native retriever for every scoped hop."""
    def __init__(self, original, index):
        self.original = original
        self.index = index
        self.mode = "baseline"
        self.calls = 0
        self.expanded = 0

    def __call__(self, query, k, now, session=_OWN):
        self.calls = 1
        self.expanded = 0
        if self.mode == "baseline" or k <= 0 or not query or not query.strip():
            return self.original(query, k, now, session)
        base = self.original(query, max(k, 8), now, session)
        if not base:
            return base
        qwords = terms(query)
        visited = set()
        seen = {h.message.id for h in base[:8]}
        original_ids = {h.message.id for h in base}
        merged = {h.message.id: (1 / (8 + i), h) for i, h in enumerate(base, 1)}
        frontier = base[:8]
        for hop in range(2, 4 if self.mode == "hybrid3" else 3):
            bridges = self.index.select(frontier, qwords, visited, self.mode != "entity2")
            next_frontier = []
            for bridge, parent, bridge_ids in bridges:
                visited.add(bridge)
                # The bridge is the search query. The original query's candidates
                # retain independent rank priority, so expansion cannot erase them.
                hits = self.original(bridge, 30, now, session)
                self.calls += 1
                self.expanded += 1
                for rank, h in enumerate(hits, 1):
                    mid = h.message.id
                    if mid == parent or mid not in bridge_ids:
                        continue
                    score = (.68 ** (hop - 1)) / (8 + rank)
                    reasons = [*h.reasons, f"hop{hop}: bridge={bridge!r} via #{parent}"]
                    old = merged.get(mid)
                    if old is None or score > old[0]:
                        merged[mid] = (score, Hit(h.message, h.score, reasons))
                    if mid not in seen:
                        seen.add(mid)
                        next_frontier.append((score, h))
            # Hop 3 executes only with novel reachable frontier and novel bridges.
            if not next_frontier:
                break
            frontier = [h for _, h in sorted(next_frontier, key=lambda x: (-x[0], x[1].message.id))[:8]]
        if not self.expanded:
            return base[:k]
        # Native per-search dedupe is supplemented by exact cross-hop text dedup.
        result, text_seen = [], set()
        for _, h in sorted(merged.values(), key=lambda x: (-x[0], x[1].message.id)):
            key = T.fold(h.message.content).strip()
            if key in text_seen:
                continue
            text_seen.add(key)
            result.append(h)
            if len(result) >= k:
                break
        return result
