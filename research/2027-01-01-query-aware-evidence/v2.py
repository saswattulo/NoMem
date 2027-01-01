"""Exploratory narrow extensions; no production behavior."""
import re
from collections import defaultdict
from itertools import combinations
from organize import route,known_subjects,REL,COUNT,plural_word
from events import fields

DIRECTIVE=re.compile(r"^\s*(?:name|tell me|show me|give me|provide|identify)\s+(?:(?:all|every|the|of)\s+)*(.+?)\s+__SUBJECT__\b",re.I)
POS_DIRECTIVE=re.compile(r"^\s*(?:name|tell me|show me|give me|provide|identify)\s+(?:(?:all|the)\s+)*__SUBJECT__(?:['’]s)\s+(.+?)(?:\?|\.|$)",re.I)

def route_v2(query,speakers):
    kind,subject=route(query,speakers)
    if kind!="native":return kind,subject
    subjects,rem=known_subjects(query,speakers)
    if len(subjects)!=1 or REL.search(rem) or COUNT.search(rem):return kind,subject
    s=subjects[0]
    marked=re.sub(r"(?<!\w)"+re.escape(s)+r"(?!\w)","__SUBJECT__",query,flags=re.I)
    for pat in (DIRECTIVE,POS_DIRECTIVE):
        match=pat.search(marked)
        if match and any(plural_word(w) for w in re.findall(r"[A-Za-z]+",match.group(1))):
            return "aggregation",s
    return kind,subject

def strict_event_links(blocks):
    """Pair evidence only. Ambiguous key anywhere in snapshot blocks linking."""
    groups=defaultdict(list);bad=set();dates=defaultdict(set)
    for b in blocks:
        ids,ds,uncertain=fields(b.raw)
        for event in ids:
            key=(b.speaker,event)
            if not b.speaker or len(ids)!=1 or len(ds)>1 or uncertain:
                bad.add(key)
            groups[key].append(b.id);dates[key].update(ds)
    result=set()
    for key,mids in groups.items():
        if key not in bad and len(dates[key])<=1:
            result.update(tuple(sorted(p)) for p in combinations(mids,2))
    return result
