"""Deterministic, source-preserving table-aware segmentation of Poppler layout text.

All provenance uses zero-based, half-open canonical source word ranges.
No question, evidence, company profile, answer, or model is used to segment.
This recognizes candidate table rows; it does not infer column semantics.
"""
from dataclasses import dataclass
import re
import unicodedata

WORD=re.compile(r"\S+")
CELL=re.compile(r"\S+(?: \S+)*")
NUM=re.compile(r"^(?:[$€£¥]\s*)?(?:\(?[+\-−]?\d[\d,]*(?:\.\d+)?\)?%?|[—–-]|\(?\d+\)?[a-z])$",re.I)
HEADER=re.compile(r"\b(?:19\d{2}|20\d{2}|millions?|billions?|thousands?|percent|unaudited|years? ended|months? ended|as of|per share|currency)\b",re.I)

def norm(s):
    return "".join(unicodedata.normalize("NFKC",s).casefold().split())

@dataclass
class Page:
    text:str
    number:int
    def __post_init__(self):
        self.words=list(WORD.finditer(self.text))
        self.lines=[]
        i=0; offset=0
        for line in self.text.splitlines(keepends=True):
            end=offset+len(line)
            lo=i
            while i<len(self.words) and self.words[i].start()<end: i+=1
            self.lines.append((lo,i,line.rstrip("\r\n")))
            offset=end
        assert i==len(self.words)
    def piece(self,lo,hi):
        if not 0<=lo<hi<=len(self.words): raise ValueError("invalid source range")
        return self.text[self.words[lo].start():self.words[hi-1].end()]
    def ranges(self,lo,hi,cap):
        return [(lo0,min(lo0+cap,hi)) for lo0 in range(lo,hi,cap)]
    def block(self,ranges,idx,kind):
        # Keep the verbatim source characters within each range, including
        # separators, minus signs, unit strings, punctuation and row labels.
        return dict(id=f"{self.number}:{idx}",text="\n".join(self.piece(a,b) for a,b in ranges),
                    ranges=[[self.number,a,b] for a,b in ranges],kind=kind)
    def exact(self,snippet):
        # Same NFKC/casefold/whitespace policy as PR #102, with provenance at
        # source word granularity instead of representation-dependent chunks.
        needle=norm(snippet); parts=[norm(w.group()) for w in self.words]
        hay="".join(parts); start=hay.find(needle)
        if not needle or start<0 or hay.find(needle,start+1)>=0: return None
        off=0; idx=[]
        for i,s in enumerate(parts):
            if off<start+len(needle) and off+len(s)>start: idx.append(i)
            off+=len(s)
        return [self.number,idx[0],idx[-1]+1] if idx else None

def cells(line):
    return [(m.start(),m.group().strip()) for m in CELL.finditer(line)]

def row_signature(line):
    parts=cells(line)
    if len(parts)<3: return None
    # At least two trailing numeric columns, and alphabetic label on the left.
    k=len(parts)
    while k>0 and NUM.fullmatch(parts[k-1][1]) is not None: k-=1
    if len(parts)-k<2 or k==0 or not any(re.search(r"[A-Za-z]",t) for _,t in parts[:k]):
        return None
    return tuple(pos for pos,_ in parts[k:])

def compatible(a,b):
    # Poppler right-aligns numbers. Their starts vary with length, so allow a
    # modest column position tolerance; do not assert header/value alignment.
    return len(a)==len(b) and all(abs(x-y)<=6 for x,y in zip(a,b))

def table_runs(p):
    sig={i:row_signature(t) for i,(_,_,t) in enumerate(p.lines)}
    groups=[]; current=[]
    for i,s in sig.items():
        if s is None: continue
        if current and i-current[-1]<=2 and compatible(sig[current[-1]],s) and (
              i-current[-1]==1 or not p.lines[i-1][2].strip()):
            current.append(i)
        else:
            if len(current)>=2: groups.append(current)
            current=[i]
    if len(current)>=2: groups.append(current)
    return groups

def baseline(p):
    return [p.block([(a,b)],i,"fixed") for i,(a,b) in enumerate(p.ranges(0,len(p.words),220))]

def layout(p):
    blocks=[]; cursor=0
    def emit(ranges,kind):
        if ranges: blocks.append(p.block(ranges,len(blocks),kind))
    def prose(a,b):
        for r in p.ranges(a,b,220): emit([r],"prose")
    for rr in table_runs(p):
        start=p.lines[rr[0]][0]; end=p.lines[rr[-1]][1]
        if start<cursor: raise AssertionError("overlapping table runs")
        # Copy at most two immediately preceding header-like lines, within
        # same page, as verbatim context (not parsed metadata). Retain those
        # words in prose as well. Do not reach back into the prior table.
        hdr=[]
        for j in range(rr[0]-1,max(-1,rr[0]-3),-1):
            a,b,t=p.lines[j]
            if a<cursor or a==b or not HEADER.search(t) or b-a>45: break
            hdr.insert(0,(a,b))
        prose(cursor,start)
        # Three consecutive detected rows per block, capped at 120 body words.
        # Preserve all intermediate lines and never split normal rows; fallback
        # to ordinary fixed chunks for unusually wide single rows.
        a=start; rows=0
        for j in rr:
            b=p.lines[j][1]
            if rows and (rows>=3 or b-a>120):
                prev=p.lines[rr[rr.index(j)-1]][1]
                emit(hdr+[(a,prev)],"table")
                a=prev; rows=0
            if b-a>120:
                # Oversized single row/continuation: preserve, do not invent
                # associations. Explicit fallback rather than a partial row.
                for x,y in p.ranges(a,b,220): emit([(x,y)],"table_fallback")
                a=b; rows=0
            else:
                rows+=1
        if a<end: emit(hdr+[(a,end)],"table")
        cursor=end
    prose(cursor,len(p.words))
    # Coverage must be exact, regardless of repeated header provenance.
    seen={i for b in blocks for page,lo,hi in b["ranges"] for i in range(lo,hi)}
    if seen!=set(range(len(p.words))): raise AssertionError("source coverage loss")
    return blocks
