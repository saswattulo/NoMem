"""Research-only deterministic count on authoritative structured events.

Not a free-text extractor. An integrator declares whether the authorized
source set is complete and supplies immutable occurrence IDs and revision
ordering. This counts current completed occurrences in that source scope,
not arbitrary real-world conversation events.
"""
from dataclasses import dataclass
from collections import defaultdict

@dataclass(frozen=True)
class Observation:
    user: str
    session: str
    namespace: str | None
    occurrence: str | None
    subject: str
    kind: str
    rev: int
    state: str

def completed_count(observations, *, user, sessions, subject, kind, complete_coverage=False):
    """Exact count only when trusted source coverage and identity are complete.
    No text inference, no cross-tenant/session leakage, no old-revision double count.
    """
    scoped=[o for o in observations if o.user==user and o.session in sessions]
    by=defaultdict(list);uncertain=False
    for o in scoped:
        if not o.namespace or not o.occurrence:
            if o.subject==subject and o.kind==kind:uncertain=True
            continue
        by[o.namespace,o.occurrence].append(o)
    known=0
    for key,rr in by.items():
        if not any(o.subject==subject and o.kind==kind for o in rr):continue
        # A key whose subjects/kinds disagree is ambiguous; don't arbitrarily
        # assign it to one subject. Reject all unsupported states/revisions.
        if len({(o.subject,o.kind) for o in rr})!=1 or any(type(o.rev)!=int or o.rev<0 or o.state not in {"planned","completed","cancelled"} for o in rr):
            uncertain=True;continue
        latest=max(o.rev for o in rr)
        states={o.state for o in rr if o.rev==latest}
        if len(states)!=1:
            uncertain=True;continue
        known+=states=={"completed"}
    return dict(known_completed=known,exact=known if complete_coverage and not uncertain else None,
                uncertain=uncertain,coverage_declared=bool(complete_coverage))
