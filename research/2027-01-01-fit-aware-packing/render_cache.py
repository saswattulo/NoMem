"""Research-only per-build bounded memoization. Exact cache keys; no core changes."""
from collections import OrderedDict
from contextlib import contextmanager


class BoundedMemo:
    def __init__(self, max_entries, max_chars):
        self.max_entries=max_entries
        self.max_chars=max_chars
        self.items=OrderedDict()
        self.chars=0
        self.hits=0
        self.misses=0
        self.evictions=0
        self.peak_chars=0

    def get(self,key,fn,weight):
        if key in self.items:
            self.hits+=1
            value, size=self.items.pop(key)
            self.items[key]=(value,size)
            return value
        self.misses+=1
        value=fn()
        size=weight(value)
        if size>self.max_chars:
            return value
        while self.items and (len(self.items)>=self.max_entries or self.chars+size>self.max_chars):
            _,(_,old)=self.items.popitem(last=False)
            self.chars-=old
            self.evictions+=1
        self.items[key]=(value,size)
        self.chars+=size
        self.peak_chars=max(self.peak_chars,self.chars)
        return value

    def stats(self):
        return {k:getattr(self,k) for k in ("hits","misses","evictions","peak_chars")}


@contextmanager
def memoized(mem,mode):
    """Caller must exclusively own the instance/counter for this build.

    Cache sizes are character accounting, not measured Python heap bytes.
    All content is discarded on exit, including exceptions.
    """
    if mode not in {"native","lines","counts","combined"}:
        raise ValueError(mode)
    line_cache=BoundedMemo(1024,512*1024)
    count_cache=BoundedMemo(256,1024*1024)
    native_line=mem._retrieved_line
    counter=mem.counter
    native_count=counter.count_message
    had_line="_retrieved_line" in vars(mem)
    had_count="count_message" in vars(counter)
    old_line=vars(mem).get("_retrieved_line")
    old_count=vars(counter).get("count_message")

    def line(m,label="",note=""):
        timed=getattr(mem,"_timed",None)
        # Native render inputs, including source scope and selection-dependent strings.
        key=(m.id,m.role,m.content,m.created_at,m.session_id,mem.session_id,
             label,note,mem.resolve_dates,mem.guard_memories,
             timed is None or m.id in timed)
        # m.content may be the same object as the stored string; count conservatively.
        return line_cache.get(key,lambda:native_line(m,label,note),
                              lambda v:len(m.content)+len(label)+len(note)+len(v)+64)

    def count(role,content):
        # Exact text keys preserve BPE boundaries and all role/formatting overhead.
        return count_cache.get((role,content),lambda:native_count(role,content),
                               lambda v:len(content)+len(role)+64)

    try:
        if mode in {"lines","combined"}:
            mem._retrieved_line=line
        if mode in {"counts","combined"}:
            counter.count_message=count
        yield {"lines":line_cache,"counts":count_cache}
    finally:
        if mode in {"lines","combined"}:
            if had_line: mem._retrieved_line=old_line
            else: del mem._retrieved_line
        if mode in {"counts","combined"}:
            if had_count: counter.count_message=old_count
            else: del counter.count_message
        # Explicitly clear even when caller retains stats references.
        line_cache.items.clear()
        count_cache.items.clear()
