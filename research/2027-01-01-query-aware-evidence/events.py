"""Event identity links, not a counter. Never delete or rewrite evidence."""
from collections import defaultdict
from itertools import combinations
import re
from nomem import textnorm as T

# Explicit ID discriminator. Numeric dates or free-text names are not IDs.
ID=re.compile(r"\b(?:event|incident|appointment|session|visit|trip|meeting|ticket|order|workout|transaction|case|booking|run)\s+(?:id|ref|reference|#)\s*[:=#-]?\s*([A-Za-z]{1,8}-?[0-9]{2,12}|[0-9]{3,12})\b",re.I)
DATE=re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
NEG=re.compile(r"\b(?:not|never|cancelled|canceled|didn't|did not|no show|planned|plan to|will|might|scheduled)\b",re.I)

def fields(raw):
    # Retain record kind in key: order ref AB-123 != event ref AB-123.
    pairs=[]
    for m in ID.finditer(raw):
        kind=m.group(0).split()[0].casefold()
        pairs.append((kind,m.group(1).upper()))
    ids=set(pairs);dates=set(DATE.findall(raw))
    return ids,dates,bool(NEG.search(raw))

def event_links(blocks):
    """Return pair IDs: surface, strong scoped ID, weak date+surface.

    Speaker is a conservative identity namespace; a different speaker
    referencing the same event is left for the reader (no cross-scope merge).
    Ambiguous/multiple dates, multiple IDs, or uncertain/negative polarity
    block strong links. All source text retained by caller.
    """
    f={b.id:fields(b.raw) for b in blocks}
    canon={b.id:T.fold(b.raw).strip() for b in blocks}
    surface=set();strong=set();weak=set()
    for a,b in combinations(blocks,2):
        key=tuple(sorted((a.id,b.id)))
        if not a.speaker or a.speaker!=b.speaker: continue
        if canon[a.id]==canon[b.id]:surface.add(key)
        x,dx,nx=f[a.id];y,dy,ny=f[b.id]
        if nx or ny or len(dx)>1 or len(dy)>1 or len(x)>1 or len(y)>1 or (dx and dy and dx!=dy):
            continue
        if len(x)==len(y)==1 and x==y:
            strong.add(key)
        # Weak, exact surface on explicit date; same-day repeats may still
        # be distinct. Not a merge and not a strong link.
        if len(dx)==len(dy)==1 and dx==dy and canon[a.id]==canon[b.id]:
            weak.add(key)
    return {"surface":surface,"strong_id":strong,"weak_date_surface":weak}
