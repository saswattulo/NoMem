"""Scope-aware negation, hedge and experiencer cues (ConText-style, no model).

Clinical NLP has handled "the patient denies chest pain" with rules for
twenty years (NegEx, Chapman et al. 2001; ConText, Harkema et al. 2009).
The idea carries over to chat memory unchanged: a *trigger* ("not", "no
longer", "never") opens a scope, the scope runs to a *terminator* ("but",
"however", a clause boundary), and each fact inside it gets three
properties:

``negated``       "I don't work at Google anymore"
``hypothetical``  "If I get the job, I will move to Berlin", "I might ..."
``uncertain``     "I think", "maybe", "probably" (CoNLL-2010 hedge cues)
``other``         the fact is about someone else ("My sister isn't vegan")

plus ``episodic`` for a statement limited to one occasion ("I didn't drink
coffee this morning"), which never changes a standing fact.

:func:`scopes` splits a sentence into clauses and reads these properties for
each. For a negated clause it also gives ``plain``: the clause with the
negation taken out ("i work at google ,"), so the same slot patterns that
read "I work at Google" can read its negation. Pseudo-triggers ("not only",
"no doubt", "can't wait", "not sure") are not negations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

# Terminators: a scope never crosses one.
_TERMINATOR = re.compile(
    r"\s*(?:[,;:]|\s[-—]\s|\b(?:but|however|although|though|whereas|except|because|so that|so)\b)\s*", re.I)

# A sentence that opens with a condition is hypothetical all the way through:
# "If I get the job, I will move to Berlin".
_CONDITIONAL_OPEN = re.compile(r"^\W*(?:if|unless|in case|suppose|supposing|even if|what if|imagine)\b", re.I)

_PSEUDO = re.compile(
    r"\b(?:not only|not just|no doubt|not sure|can't wait|cannot wait|not bad|no problem|never mind|"
    r"not all|not every|if not|whether or not|not that|no matter|not to mention|nothing but|"
    r"don't (?:think|know|believe|reckon|remember))\b", re.I)

_NEGATION = re.compile(
    r"\b(?:not|no longer|never|no more|denies|denied|n't)\b|n't\b|"
    r"\b(?:stopped|quit|gave up)\s+\w+ing\b|\b(?:stopped|quit) being\b|\b(?:came|come|got|went) off\b", re.I)

_HYPOTHETICAL = re.compile(
    r"\b(?:if|unless|in case|whether|would|could|might|should|wish|wishes|hope to|hoping to|"
    r"want to|wants to|wanna|(?:i|we) plan to|planning to|thinking (?:about|of)|considering|someday)\b"
    r"|\b(?:i|we|you)'d\b|\bi may\b", re.I)

_HEDGE = re.compile(
    r"\b(?:maybe|perhaps|probably|possibly|presumably|supposedly|apparently|likely|seems?|"
    r"i (?:think|guess|believe|suppose|reckon|suspect|assume|doubt)|i don't (?:think|believe|reckon)|"
    r"not sure|kind of|sort of)\b", re.I)
# A clause that is nothing but a hedge ("I think, ...", "Maybe,") hedges the whole sentence.
_HEDGE_ONLY = re.compile(r"^\W*(?:i (?:think|guess|believe|suppose|reckon)|maybe|perhaps|probably)\W*$", re.I)

_EPISODIC = re.compile(
    r"\b(?:today|tonight|yesterday|this (?:morning|afternoon|evening|week|weekend)|right now|at the moment|"
    r"last (?:night|week|weekend|time|monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", re.I)

_FIRST_PERSON = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|we|we're|we've|we'd)\b", re.I)
_MY_THING = re.compile(r"\b(?:my|our)\s+(\w+)", re.I)
_LEADING_PRONOUN = re.compile(r"^\W*(?:he|she|they|his|her|their)\b", re.I)
# A name as subject: "Rex doesn't ...", "Dr Lee isn't ...".
_LEADING_NAME = re.compile(
    r"^\W*(?:(?:Dr|Mr|Mrs|Ms)\.?\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+"
    r"(?:is|isn't|was|wasn't|has|hasn't|does|doesn't|did|didn't|got|just|will|won't|can|can't|said|says|told)\b")
_SOME_OF_MY = re.compile(r"\b(?:all|some|most|none|many|few|one|both|either|neither)\s+of\s+(?:my|our)\s+(\w+)", re.I)

# Person words: "my sister ..." is about the sister, not the speaker.
PEOPLE = frozenset("""
friend friends sister sisters brother brothers mom mum mother dad father parents wife husband
partner son daughter kids kid children child boss colleague colleagues coworker coworkers neighbour
neighbor neighbours neighbors roommate flatmate cousin aunt uncle grandma grandmother grandpa
grandfather niece nephew girlfriend boyfriend fiance fiancee baby family team mentor
""".split())

# Words after a negation that are part of the negation, not the fact.
_POST_CUE = re.compile(r"\b(?:anymore|any more|any longer|after all|these days|nowadays)\b", re.I)
_FILLER_ADVERBS = re.compile(r"\b(?:actually|really|just|still|even|honestly|definitely|currently)\s+", re.I)
_ING_BASE = {"taking": "take", "eating": "eat", "drinking": "drink", "using": "use", "smoking": "smoke",
             "playing": "play", "going": "go", "working": "work", "living": "live", "seeing": "see",
             "dating": "date", "learning": "learn", "studying": "study", "liking": "like", "doing": "do"}
_UNDO = [  # (pattern, replacement) applied in order to take the negation out
    (re.compile(r"\b(?:stopped|quit|gave up)\s+being\b", re.I), "am"),
    (re.compile(r"\b(?:stopped|quit|gave up)\s+(\w+ing)\b", re.I), lambda m: _ING_BASE.get(m.group(1).lower(), m.group(1))),
    (re.compile(r"\b(?:came|come|got|went) off\b", re.I), "am on"),
    (re.compile(r"\b(?:do|does|did)\s*(?:n't|\snot)\s+", re.I), ""),
    (re.compile(r"\b(is|are|was|were|have|has|had)n't\b", re.I), r"\1"),
    (re.compile(r"\b(?:no longer|never|no more|not)\s+", re.I), ""),
]


@dataclass(frozen=True)
class Scope:
    """One clause of a sentence with its ConText properties."""

    text: str
    negated: bool = False
    hypothetical: bool = False
    uncertain: bool = False
    other: bool = False
    episodic: bool = False
    plain: str = ""          # lower-cased clause with the negation taken out ("" unless negated)

    @property
    def asserted(self) -> bool:
        """A plain statement of a current fact about the speaker."""
        return not (self.hypothetical or self.other or self.episodic)


def _split(sent: str) -> list[str]:
    return [c.strip() for c in _TERMINATOR.split(sent) if c and c.strip() and re.search(r"\w", c)]


def is_negated(clause: str) -> bool:
    """A negation trigger that is not part of a pseudo-trigger ("not only")."""
    return bool(_NEGATION.search(_PSEUDO.sub(" ", clause)))


def about_someone_else(clause: str) -> bool:
    """The clause's subject is another person ("My son is not allergic", "Rex doesn't ...").

    A first-person pronoun anywhere makes it the speaker's ("my wife and I
    live in Pune"); so does a non-person "my X" ("Sarah isn't my manager"
    is about the speaker's manager).
    """
    if _FIRST_PERSON.search(clause):
        return False
    mine = [m.group(1).lower() for m in _MY_THING.finditer(clause)]
    if mine and clause.lstrip(" \"'(").lower().startswith(("my ", "our ")):
        return mine[0] in PEOPLE or (len(mine) > 1 and mine[0] in ("best", "older", "younger", "little", "big"))
    some = _SOME_OF_MY.search(clause)
    if some:
        return some.group(1).lower() in PEOPLE
    if mine:
        return False
    return bool(_LEADING_PRONOUN.search(clause) or _LEADING_NAME.search(clause))


def undo_negation(clause: str) -> str:
    """``"I don't work at Google anymore"`` -> ``"i work at google ,"``.

    Post-cues ("anymore", "after all") become a comma so a slot value stops
    before them; filler adverbs ("actually") go so patterns line up.
    """
    out = _PSEUDO.sub(lambda m: m.group(0).replace(" ", "_"), clause)
    for pat, rep in _UNDO:
        out = pat.sub(rep, out)
    out = _POST_CUE.sub(",", out)
    out = _FILLER_ADVERBS.sub("", out)
    out = re.sub(r"\s+", " ", out.replace("_", " ")).strip()
    return out.lower()


@lru_cache(maxsize=4096)
def scopes(sent: str) -> tuple[Scope, ...]:
    """The clauses of ``sent`` with negation, hypothetical, hedge, experiencer and episodic flags."""
    conditional = bool(_CONDITIONAL_OPEN.search(sent))
    parts = _split(sent)
    hedged_sentence = bool(parts) and bool(_HEDGE_ONLY.match(parts[0]))
    out = []
    for c in parts:
        neg = is_negated(c)
        out.append(Scope(
            text=c,
            negated=neg,
            hypothetical=conditional or bool(_HYPOTHETICAL.search(c)),
            uncertain=hedged_sentence or bool(_HEDGE.search(c)),
            other=about_someone_else(c),
            episodic=bool(_EPISODIC.search(c)),
            plain=undo_negation(c) if neg else "",
        ))
    return tuple(out)
