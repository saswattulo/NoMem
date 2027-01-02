"""Research-only ordering with trusted author, provenance and optional subject metadata.

Source author is not semantic subject. Do not extract trusted labels from text.
The caller must supply authenticated metadata on an already authorized set.
"""
from dataclasses import dataclass
import re
from collections import Counter

@dataclass(frozen=True)
class Source:
    id: int
    author: str
    origin: str | None
    turn: int
    line: str
    subject: str | None = None

COUNT=re.compile(r"\b(?:how many|how much|number of|count|total|sum|average|percentage)\b",re.I)
REL=re.compile(r"\b(?:you|your|yours|we|our|ours|they|their|theirs|he|she|his|hers?|both|versus|vs|compar\w*|difference|different from|respectively|each other|who|whose|before|after|first|last|most recent|earliest|latest|previous|next)\b",re.I)
SELF=re.compile(r"\b(?:i|my|me|mine)\b",re.I)
DIRECT=re.compile(r"^\s*(?:list|enumerate|name all|give me (?:all|a list of))\b",re.I)
WH=re.compile(r"^\s*(?:what|which)\s+(.+?)\s+(?:did|do|have|had|am|was|will|would|can|could)\s+i\b",re.I)
POS=re.compile(r"^\s*(?:what|which)\s+(?:are|were)\s+my\s+(.+?)\??$",re.I)
IRREG={"people","children","men","women","feet","teeth","mice","geese","criteria"}
SING={"news","business","status","address","series","species","class","glass","success","happiness","progress","means","this","was","has","does"}
def plural(s):
    return any(w in IRREG or (len(w)>=3 and w.endswith("s") and not w.endswith(("ss","us","is")) and w not in SING)
               for w in re.findall(r"[a-z]+",s.casefold()))

def route(q):
    # Only explicit self-list questions. Conservative fallback for counts,
    # relations, comparisons, temporal updates and unclear ownership.
    if not SELF.search(q) or COUNT.search(q) or REL.search(q):return "native"
    if DIRECT.search(q):return "self_list"
    for pat in (WH,POS):
        m=pat.search(q)
        if m and plural(m.group(1)):return "self_list"
    return "native"

ARMS=("native","role_first","origin_stable","origin_turn","routed_origin","routed_head4","routed_subject")
def grouped(blocks, key, *, turn=False, target=None):
    groups={}
    for b in blocks:
        k=key(b)
        # Missing metadata must never create a synthetic shared origin/subject.
        groups.setdefault(("value",k) if k is not None else ("unknown",b.id),[]).append(b)
    keys=list(groups)
    k=("value",target)
    if target is not None and k in groups:keys.remove(k);keys.insert(0,k)
    return [b for k in keys for b in (sorted(groups[k],key=lambda z:z.turn) if turn else groups[k])]

def order(blocks,arm,q,*,trusted_subject=None):
    b=list(blocks)
    if arm=="native":return b
    if arm=="role_first":return sorted(b,key=lambda z:z.author!="user")
    if arm=="origin_stable":return grouped(b,lambda z:z.origin)
    if arm=="origin_turn":return grouped(b,lambda z:z.origin,turn=True)
    if route(q)!="self_list":return b
    if arm=="routed_origin":return grouped(b,lambda z:z.origin)
    if arm=="routed_head4":return b[:4]+grouped(b[4:],lambda z:z.origin)
    # Never infer subject from author; fallback to provenance with user/assistant
    # relations intact unless every block has explicit trusted subject metadata.
    if arm=="routed_subject":
        if trusted_subject is not None and all(z.subject is not None for z in b):
            return grouped(b,lambda z:z.subject,target=trusted_subject)
        return grouped(b,lambda z:z.origin)
    raise ValueError(arm)

def verify(a,b):
    if len({z.id for z in a})!=len(a) or Counter(a)!=Counter(b):raise AssertionError("source permutation")

QUANT_REL=re.compile(r"\b(?:you|your|yours|we|our|ours|they|their|theirs|he|she|his|hers?|both|versus|vs|compar\w*|difference|different from|respectively|each other|who|whose|more than|less than|higher|lower|earlier|later|faster|slower|most|least)\b",re.I)
def route_v2(q):
    if SELF.search(q) and COUNT.search(q) and not QUANT_REL.search(q):return "quantitative"
    return route(q)

# Keep v1 router intact. V2 is used only by the amended benchmark.
def order_v2(blocks,arm,q,*,trusted_subject=None):
    if arm in ("native","role_first","origin_stable","origin_turn"):
        return order(blocks,arm,q, trusted_subject=trusted_subject)
    b=list(blocks)
    if route_v2(q)=="native":return b
    if arm=="routed_origin":return grouped(b,lambda z:z.origin)
    if arm=="routed_head4":return b[:4]+grouped(b[4:],lambda z:z.origin)
    if arm=="routed_subject":
        if trusted_subject is not None and all(z.subject is not None for z in b):
            return grouped(b,lambda z:z.subject,target=trusted_subject)
        return grouped(b,lambda z:z.origin)
    raise ValueError(arm)
