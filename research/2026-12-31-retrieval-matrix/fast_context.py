"""Memoize only identical rendered archival lines within one context build.

Outputs must match native exactly. This accelerates evidence experiments but
cached timings are NOT standalone native latency.
"""
from contextlib import contextmanager

@contextmanager
def memoized_lines(mem):
    native = mem._retrieved_line
    cache={}
    def line(m,label="",note=""):
        # Timed state can change when the candidate set changes. Include the
        # actual decision in the key so relative-time rendering stays exact.
        timed=getattr(mem,"_timed",None)
        key=(m.id,label,note,mem.resolve_dates,mem.guard_memories,
             timed is None or m.id in timed)
        if key not in cache:
            cache[key]=native(m,label,note)
        return cache[key]
    mem._retrieved_line=line
    try:
        yield
    finally:
        mem._retrieved_line=native
