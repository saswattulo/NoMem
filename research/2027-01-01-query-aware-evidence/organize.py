"""Immutable, whole-block reordering; no retrieval changes or generated facts."""
from dataclasses import dataclass
import re
from collections import Counter
from itertools import combinations

@dataclass(frozen=True)
class Block:
    id: int
    speaker: str | None
    timestamp: float
    text: str
    raw: str

MODES=("native","chronological","speaker","speaker_date","routed_stable","routed_date")
# Pronouns and relations remain intentionally conservative. E.g. a question
# about "both" named subjects need not be a count even if it starts how many.
REL=re.compile(r"\b(?:both|versus|vs\.?|compared|compare|comparison|difference|different from|in common|shared between|relationship between|respectively|each other|which of them|who|whose)\b",re.I)
COUNT=re.compile(r"\b(?:how many|number of|count(?: the| all| up)?)\b",re.I)
DURATION=re.compile(r"\bhow many\s+(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?|miles?|kilomet(?:er|re)s?|dollars?|rupees?|percent)\b",re.I)
LIST=re.compile(r"\b(?:list|enumerate)\b|\b(?:what|which)\s+(?:types|kinds|sorts)\s+of\b",re.I)
QHEAD=re.compile(r"^\s*(?:what|which)\s+(.+?)(?:\s+(?:did|does|do|has|have|had|was|were|is|are|can|could|would|will)\b|\?)",re.I)
BEPOS=re.compile(r"^\s*(?:what|which)\s+(?:are|were)\s+(.+?)\??$",re.I)
NOT_PLURAL={"is","was","does","has","his","hers","its","this","as","us","news","business","status","address","means","series","species","class","glass","less","more","progress","success","happiness","ours","theirs","ourselves","themselves","yours","yes"}

def plural_word(w):
    w=w.casefold().strip("'’")
    return w in {"people","children","men","women","feet","teeth","mice","geese"} or (len(w)>=4 and w.endswith("s") and not w.endswith(("ss","us","is")) and w not in NOT_PLURAL)

def known_subjects(query,speakers):
    # Longest-first disjoint matching for names such as Ann and Ann Lee.
    rem=query;out=[]
    for s in sorted(set(sp for sp in speakers if sp), key=lambda x:(-len(x),x)):
        pat=r"(?<!\w)"+re.escape(s)+r"(?:['’]s)?(?!\w)"
        rem,n=re.subn(pat," ",rem,flags=re.I)
        if n:out.append(s)
    return out,rem

def route(query,speakers):
    subjects,rem=known_subjects(query,speakers)
    if len(subjects)!=1 or REL.search(rem):
        return "native",None
    if COUNT.search(rem):
        if DURATION.search(rem):return "native",None
        return "count",subjects[0]
    if LIST.search(rem):
        return "aggregation",subjects[0]
    for pattern in (QHEAD,BEPOS):
        m=pattern.search(rem)
        if m and any(plural_word(w) for w in re.findall(r"[A-Za-z]+",m.group(1))):
            return "aggregation",subjects[0]
    return "native",None

def order_blocks(blocks,mode,query="",speakers=()):
    blocks=list(blocks)
    target=None
    if mode.startswith("routed_"):
        kind,target=route(query,speakers)
        mode=("native" if kind=="native" else "chronological" if kind=="count" else
              "speaker_date" if mode=="routed_date" else "speaker")
    if mode=="native":return blocks
    if mode=="chronological":
        return sorted(blocks,key=lambda b:(b.timestamp,b.id))
    if mode not in ("speaker","speaker_date"):raise ValueError(mode)
    groups={}
    for b in blocks:groups.setdefault(b.speaker,[]).append(b)
    keys=list(groups)
    if target in groups and target is not None:
        keys.remove(target);keys.insert(0,target)
    if mode=="speaker_date":
        for k in keys:groups[k].sort(key=lambda b:(b.timestamp,b.id))
    return [b for k in keys for b in groups[k]]

def assert_permutation(before,after):
    if len(before)!=len(after) or len({x.id for x in before})!=len(before) or Counter(before)!=Counter(after):
        raise AssertionError("source blocks changed, dropped, duplicated, or injected")

def proximity(ids,gold):
    pos=[i for i,x in enumerate(ids) if x in gold]
    if len(pos)<2:return None
    return {"gap":pos[-1]-pos[0]+1-len(pos),
            "pair_distance":sum(b-a for a,b in combinations(pos,2))/(len(pos)*(len(pos)-1)/2),
            "first":pos[0],"mean_position":sum(pos)/len(pos),"gold_present":len(pos)}

def inversions(blocks):
    return sum(a.timestamp>b.timestamp for a,b in combinations(blocks,2))
