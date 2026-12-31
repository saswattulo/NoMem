"""Research-only deterministic concept sidecar. No raw text or core changes."""
import re
from collections import defaultdict
from nomem.textnorm import fold, words
from nomem.retrieval import Hit

IDENT = re.compile(r"(?<![A-Za-z0-9])(?:R|P|C|A|E|U)[0-9]{3}(?![A-Za-z0-9])", re.I)

def identifiers(text):
    return {s.upper() for s in IDENT.findall(text)}

class Concepts:
    def __init__(self, aliases):
        self.aliases = {c: tuple(fold(a) for a in terms) for c, terms in aliases.items()}
    def tags(self, text):
        t = fold(text)
        # CJK needs substring matching; for spaced languages protect boundaries,
        # including Unicode combining marks via NoMem's own word splitting.
        w = " ".join(words(t))
        matched = set()
        for c, terms in self.aliases.items():
            for term in terms:
                if any("\u3400" <= x <= "\u9fff" for x in term):
                    ok = term in t
                else:
                    ok = (" " + " ".join(words(term)) + " ") in (" " + w + " ")
                if ok:
                    matched.add(c)
                    break
        return matched

class Sidecar:
    """Per-user, per-session test index; profile aliases never include values."""
    def __init__(self, concepts, messages):
        self.concepts = concepts
        self.postings = defaultdict(set)
        self.messages = {m.id:m for m in messages}
        for m in messages:
            for entity in identifiers(m.content):
                for tag in concepts.tags(m.content):
                    self.postings[(m.session_id,entity,tag)].add(m.id)
    def candidates(self, query, session):
        entities, tags = identifiers(query), self.concepts.tags(query)
        # Abstain if the caller hasn't provided one stable subject or one concept.
        if len(entities)!=1 or len(tags)!=1:
            return []
        entity,tag = next(iter(entities)),next(iter(tags))
        ids = set()
        for (sid,e,t),rows in self.postings.items():
            if e==entity and t==tag and (session is None or sid==session):
                ids.update(rows)
        return sorted((self.messages[i] for i in ids),key=lambda m:(-m.created_at,-m.id))

    def rank(self, query, base, k, session, mode):
        found = self.candidates(query,session)
        if not found:
            return base[:k]
        # Do not resolve contradictions; preserve multiple observed records.
        chosen = [Hit(m, 1.0, ["profile-concept"]) for m in found]
        if mode == "strict":
            return chosen[:k]
        seen = {h.message.id for h in chosen}
        return (chosen + [h for h in base if h.message.id not in seen])[:k]
