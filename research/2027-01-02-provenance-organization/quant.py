"""Research-only explicit quantitative mention extraction. Never computes sums."""
from dataclasses import dataclass
from decimal import Decimal
import re

@dataclass(frozen=True)
class Mention:
    source_id: int
    action: str
    value: Decimal
    unit: str
    span: tuple[int,int]

# Deliberately narrow grammars. Whole utterance/sentence only, not searchable
# fragments. Exact decimal via Decimal; no self-assigned event/subject ID.
AMT=r"(?P<value>(?:[1-9]\d{0,5}|0)(?:\.\d{1,2})?)"
TARGET=r"[A-Za-z][A-Za-z ,&'’-]{0,80}"
MONEY=re.compile(rf"I (?P<action>spent|paid|earned|raised) (?P<unit>USD|EUR|INR|\$|€|₹)\s*{AMT}(?: (?:on|for|from|at) {TARGET})?\.",re.I)
DIST=re.compile(rf"I (?P<action>ran|walked) {AMT} (?P<unit>km|kilometers?|miles?)(?: (?:on|at|in) {TARGET})?\.",re.I)
COUNT=re.compile(rf"I (?P<action>attended|completed|bought) {AMT} (?P<unit>items|courses|events|meetings|workshops|books|tickets|concerts|sessions)\.",re.I)
BLOCK=re.compile(r"\b(?:not|never|no|may|might|would|could|should|if|unless|plan|planned|want|wish|hope|about|around|approximately|almost|at least|at most|up to|between|instead|rather|refund|refunded|pretend|fiction|example|hypothetical|quoted|quote|suppose)\b|[\"“”]",re.I)
NORM={"$":"$","€":"EUR","₹":"INR","kilometer":"km","kilometers":"km","mile":"mile","miles":"mile"}
def extract(source_id,role,text,*,mode="strict"):
    if role!="user":return []
    if mode=="strict":
        segs=[(text.strip(),len(text)-len(text.lstrip()))]
    elif mode=="sentence":
        # Deliberately lossy sentence splitter to test local context failure.
        segs=[(m.group().strip(),m.start()+len(m.group())-len(m.group().lstrip())) for m in re.finditer(r"(?:\d+\.\d+|[^.!?\n])+[.!?]?",text)]
    else:raise ValueError(mode)
    out=[]
    for s,start in segs:
        if BLOCK.search(s):continue
        for p in (MONEY,DIST,COUNT):
            m=p.fullmatch(s)
            if not m:continue
            val=Decimal(m["value"]);unit=m["unit"].lower();unit=NORM.get(unit,unit.upper() if unit in {"usd","inr","eur"} else unit)
            if p is COUNT and val!=val.to_integral_value():continue
            out.append(Mention(source_id,m["action"].lower(),val,unit,(start,start+len(s))))
    return out
