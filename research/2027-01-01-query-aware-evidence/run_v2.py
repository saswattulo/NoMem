"""Reuse exact source-tracing harness with frozen v2 ordering policies."""
import run as r
from organize import assert_permutation
from v2 import route_v2
MODES=("native","v2_safe","v2_count_group","v2_count_chrono","v2_head4")
_base_init=r.init

def targeted(blocks,subject,chronological=False):
    groups={}
    for b in blocks:groups.setdefault(b.speaker,[]).append(b)
    keys=list(groups)
    if subject in groups:
        keys.remove(subject);keys.insert(0,subject)
    if chronological:
        for k in groups:groups[k].sort(key=lambda b:(b.timestamp,b.id))
    return [b for k in keys for b in groups[k]]

def organize_v2(blocks,mode,query="",speakers=()):
    blocks=list(blocks)
    if mode=="native":return blocks
    kind,subject=route_v2(query,speakers)
    if kind=="native":return blocks
    if kind=="count":
        if mode=="v2_count_group":return targeted(blocks,subject)
        if mode=="v2_count_chrono":return targeted(blocks,subject,True)
        return blocks
    if mode=="v2_head4":
        return blocks[:4]+targeted(blocks[4:],subject)
    return targeted(blocks,subject)

def configure():
    r.MODES=MODES;r.route=route_v2;r.order_blocks=organize_v2
def worker_init(path):
    configure();_base_init(path)
if __name__=="__main__":
    configure();r.init=worker_init;r.main()
