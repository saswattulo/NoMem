"""LLM-free contradiction detection between memories.

When something the user says now disagrees with something they said before
("my flight is at 9am" ... "actually the flight moved to 11am"), NoMem does
not pick a winner or rewrite either memory. It records a *conflict*: a link
from the older memory to the newer one, with the kind of evidence, the
values on each side and a confidence. At read time both memories are shown
with their dates and a conflict marker, and the agent's own model decides.

Four detectors, cheapest first, all deterministic:

``slot``   A single-valued slot fact (``location``, ``job``, ``address`` ...)
           got a new value, or a multi-valued one was negated ("I no longer
           like sushi"). Highest confidence: the rules already know the two
           statements are about the same attribute.
``frame``  The same sentence frame with different values: "I have 2 kids" /
           "I have 3 kids", "The meeting is at 3pm" / "The meeting is at
           5pm". Values (numbers, times, dates, names) are masked out and the
           rest of the sentence is hashed, so finding earlier sentences with
           the same frame is one indexed lookup.
``update`` A sentence with an update cue ("moved", "rescheduled", "now",
           "no longer", "actually", "instead" ...) that shares a topic word
           with an earlier sentence by the same speaker and carries a
           different value of the same type. Candidates come from the
           keyword index and, when an embedder is configured, from vector
           similarity, which also raises the confidence.

``negation`` A negated clause about the speaker with a news cue ("I don't
           have a car anymore") whose topic words are all in an earlier
           present-tense statement ("I have a car"). Scope cues
           (:mod:`nomem.scope`) keep out hypotheticals, other people,
           one-off occasions and pseudo-negations ("not only").

Recency decides direction only: the later memory is marked as the update,
the earlier as possibly outdated. Nothing is deleted or hidden.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from . import annotate as A
from .scope import Scope, is_negated, scopes

# ---------------------------------------------------------------------------
# Cues and vocabularies

UPDATE_CUE = re.compile(
    r"\b(now|no longer|not anymore|anymore|any more|actually|instead|changed|change|"
    r"switched|switching|moved|moving|relocated|rescheduled|postponed|pushed back|pushed (?:to|out|forward)|"
    r"brought forward|bumped|cancell?ed|updated?|correction|turns out|promoted|demoted|"
    r"i meant|scratch that|used to|from now on|these days|nowadays|"
    r"transferred|upgraded|downgraded|went up|went down|gone up|gone down|raised|lowered|"
    r"traded in|from next (?:week|month)|starting (?:next|tomorrow|monday|tuesday|wednesday|thursday|"
    r"friday|saturday|sunday))\b",
    re.I,
)
# Cues that say outright "the earlier statement is wrong or out of date".
STRONG_CUE = re.compile(
    r"\b(no longer|not anymore|anymore|actually|instead|changed|switched|moved|relocated|"
    r"rescheduled|postponed|pushed back|pushed (?:to|out|forward)|brought forward|cancell?ed|updated?|correction|"
    r"i meant|scratch that|from now on|now|promoted|demoted|"
    r"transferred|upgraded|downgraded|went up|went down|gone up|gone down|raised|lowered|"
    r"traded in|from next (?:week|month)|starting (?:next|tomorrow|monday|tuesday|wednesday|thursday|"
    r"friday|saturday|sunday))\b",
    re.I,
)
# Cues that say the wording of a fact changed, even with no value in it
# ("my go-to drink is coffee these days"): a strong cue or a "these days".
WORDING_CUE = re.compile(STRONG_CUE.pattern[:-3] + r"|these days|nowadays)\b", re.I)
# A statement that adds to an earlier one rather than replacing it.
ADDITIVE = re.compile(r"\b(?:also|too|as well|another|second|additionally|both)\b", re.I)
_CUE_WORDS = frozenset("""
now longer anymore any more actually instead changed change switched switching moved
moving relocated rescheduled postponed pushed back brought forward bumped cancelled
canceled update updated correction new newly turns meant scratch used nowadays days
transferred upgraded downgraded went gone up down raised lowered traded starting
promoted demoted
""".split())

# Verbs that state a current fact, not an event: a frame needs one of these
# to be compared ("I ran 5 km" twice is two runs, not a contradiction).
_STATIVE = frozenset("""
is are am 'm 're 's have has own owns live lives work works earn earns weigh weighs
cost costs drive drives use uses leaves leave starts start begins begin ends end due
""".split())

# Topic words too vague to anchor two sentences to the same fact.
_WEAK_ANCHORS = A.STOPWORDS | _CUE_WORDS | frozenset("""
time today tomorrow yesterday week weeks month months year years day days morning
evening night tonight weekend am pm i'm i've it's that's really totally next last
soon ago still always sometimes finally able hope look looks looking makes love
happy sounds sound great fun awesome glad keep trying find perfect lot bit way
""".split()) | frozenset(_NUMBER_WORDS := """
one two three four five six seven eight nine ten eleven twelve dozen
""".split())
_GREETING = re.compile(r"\b(?:hey|hi|hello|thanks|thank you|wow|congrats|congratulations|sure|yeah|"
                       r"oh|ok|okay|bye|dear|cheers|sorry|yo|aw|aww|omg|haha|good luck|go)\W*$", re.I)
_CLAUSE_SPLIT = re.compile(r"\s*(?:[,;]|\s-\s|\s—\s|\bbut\b)\s*")


def clauses(sent: str) -> list[str]:
    return [c for c in _CLAUSE_SPLIT.split(sent) if c and c.strip()]

_TIME_OF_DAY = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s?(am|pm|a\.m\.|p\.m\.)(?![a-z])|\b(\d{1,2}):(\d{2})\b", re.I)
_MONEY_OR_NUM = re.compile(r"(?:[$£€]\s?)?\b\d[\d,]*(?:\.\d+)?(?:st|nd|rd|th)?\b(?:\s?(?:%|k\b|m\b|bn\b))?")
# A count in words ("two cars", "one sibling"), not a pronoun ("the blue
# one", "no one", "one of them"): it needs a following word and no
# determiner in front.
_WORD_NUM = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_COUNT_WORD = re.compile(r"\b(" + "|".join(_WORD_NUM) + r")\s+([a-z][a-z'\-]*)", re.I)
_NOT_COUNT_BEFORE = frozenset("no any some every the this that each which another".split())
_NOT_COUNTED = frozenset({"thing", "things", "day", "time"})


def _counts(text: str) -> list[tuple[int, int, str]]:
    """``(start, end, digits)`` for each count in words in ``text``."""
    out = []
    for m in _COUNT_WORD.finditer(text):
        nxt = m.group(2).lower()
        if nxt in A.STOPWORDS or nxt in _NOT_COUNTED:
            continue
        before = text[: m.start()].split()
        if before and before[-1].lower() in _NOT_COUNT_BEFORE:
            continue
        out.append((m.start(1), m.end(1), _WORD_NUM[m.group(1).lower()]))
    return out


def _mask_counts(text: str, mask: str) -> str:
    for a, b, _ in reversed(_counts(text)):
        text = text[:a] + mask + text[b:]
    return text


# Handles and model names with letters and digits ("nightowl42") or a
# lower-case first letter ("iPhone", "eBay"): names the capitals rule misses.
_ODD_NAME = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z]*|[A-Za-z]{3,}\d{1,4})\b")
_DATE_WORDS = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?)?" + A._MONTH_RE + r"\b(?:\s+\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s*\d{4})?"
    r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b",
    re.I,
)
# A weekday that names a schedule ("on Wednesday", "Thursdays", "every
# Sunday"), not a past day ("last Friday"): compared by name, never dated.
_SCHEDULE_DAY = re.compile(
    r"(?<!\bthis )(?<!\bnext )\b(?:(?<=\blast )(?=\w+day\s+of\s+(?:the|every|each)\s+month)|(?<!\blast ))"
    r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b", re.I)


def stem(word: str) -> str:
    """Crude singular form, so "banks" meets "bank" and "dogs" meets "dog"."""
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "'s")):
        return w[:-1]
    return w


# ---------------------------------------------------------------------------
# Values: the parts of a sentence that can change while the topic stays

@dataclass
class Values:
    num: set = field(default_factory=set)
    time: set = field(default_factory=set)
    day: set = field(default_factory=set)
    date: set = field(default_factory=set)
    ent: set = field(default_factory=set)

    def kinds(self) -> dict:
        return {"num": self.num, "time": self.time, "day": self.day, "date": self.date, "ent": self.ent}

    def any(self) -> bool:
        return bool(self.num or self.time or self.day or self.date or self.ent)

    def update(self, other: "Values") -> None:
        for k, v in other.kinds().items():
            self.kinds()[k].update(v)


def _norm_time(m: re.Match) -> str:
    if m.group(3):
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3).lower()[0]
        h = h % 12 + (12 if ap == "p" else 0)
    else:
        h, mi = int(m.group(4)), int(m.group(5))
    return f"{h:02d}:{mi:02d}"


def sentence_values(sent: str, ref: float) -> Values:
    """Values in a sentence, clause by clause (see :func:`clause_values`)."""
    v = Values()
    for c in clauses(sent):
        v.update(clause_values(c, ref))
    return v


def clause_values(sent: str, ref: float) -> Values:
    """Numbers, times of day, upcoming dates and names in one clause.

    Only dates from the day before ``ref`` onwards count: a plan can be
    moved, a past event cannot. A capitalised word that opens the clause
    or follows a greeting ("Wow, Dave", "Hey John") is not a value.
    """
    v = Values()
    rest = sent
    for m in _TIME_OF_DAY.finditer(sent):
        v.time.add(_norm_time(m))
    rest = _TIME_OF_DAY.sub(" ", rest)
    for m in _SCHEDULE_DAY.finditer(rest):
        v.day.add(m.group(1).lower())
    rest = _SCHEDULE_DAY.sub(" ", rest)
    for a, b in A.parse_times(rest, ref):
        if b < ref:
            continue
        v.date.add(datetime.fromtimestamp(a).strftime("%Y-%m-%d") + (
            "" if b - a < 86400 else "/" + datetime.fromtimestamp(b).strftime("%Y-%m-%d")))
    rest = _DATE_WORDS.sub(" ", rest)
    for m in _ODD_NAME.finditer(rest):
        v.ent.add(m.group(0).lower())
    rest = _ODD_NAME.sub(" ", rest)
    for n in _MONEY_OR_NUM.findall(rest):
        n = n.replace(",", "").replace(" ", "").lower()
        if n:
            v.num.add(n)
    v.num.update(d for _, _, d in _counts(rest))
    low = rest.lower()
    for e in A.entities(rest):
        if any(ch.isdigit() for ch in e) or any(w in A.STOPWORDS or w in _CUE_WORDS for w in e.split()):
            continue
        i = low.find(e)
        before = low[:i].strip()
        if i < 0 or not before or not re.search(r"[a-z0-9]", before) or _GREETING.search(before):
            continue
        v.ent.add(e)
    return v


def values_conflict(old: Values, new: Values, strong: bool = False) -> Optional[tuple[str, str, str]]:
    """``(kind, old_values, new_values)`` when the same kind of value changed.

    Normally both sides need a value the other lacks. With a ``strong`` cue
    ("correction: it's Muffin, Biscuit was my old cat") a new value is
    enough even when the old one is mentioned again.
    """
    for kind in ("time", "day", "date", "num", "ent"):
        a, b = old.kinds()[kind], new.kinds()[kind]
        if a and b and (b - a) and ((a - b) or strong):
            return kind, ", ".join(sorted(a - b) or sorted(a)), ", ".join(sorted(b - a))
    return None


# ---------------------------------------------------------------------------
# Frames: a sentence with its values masked, hashed

_MASK = re.compile(r"\x00+(?:\s+\x00+)*")


_FILLER = frozenset({"so", "well", "oh", "hey", "btw", "just", "also", "still"})


def frame(sent: str) -> Optional[str]:
    """A hashable frame for a stative sentence that carries a value, else None.

    "The meeting is at 3pm" and "The meeting is at 5pm" share the frame
    ``the meeting is at <v>``; a sentence with no value or no stative verb has none.
    """
    body = A._SPEAKER_PREFIX.sub("", sent).strip()
    if not body or body.endswith("?"):
        return None
    toks = _frame_tokens(body)
    if toks is None:
        return None
    words = [t for t in toks if t != "\x00"]
    if len(toks) < 3 or not (set(words) & _STATIVE):
        return None
    if not any(w not in A.STOPWORDS and w not in _STATIVE for w in words):
        return None  # nothing but function words around the value
    key = " ".join("<v>" if t == "\x00" else t for t in toks)
    return hashlib.blake2b(key.encode(), digest_size=8).hexdigest()


def _frame_tokens(body: str) -> Optional[list[str]]:
    """Stemmed words with each run of values masked to one ``\\x00``; None without a value."""
    masked = _TIME_OF_DAY.sub("\x00", body)
    masked = _DATE_WORDS.sub("\x00", masked)
    masked = _ODD_NAME.sub("\x00", masked)
    masked = _MONEY_OR_NUM.sub("\x00", masked)
    masked = _mask_counts(masked, "\x00")
    # Capitalised spans past the first word are names/places.
    masked = re.sub(r"(?<=[\w,;:] )[A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+)*", "\x00", masked)
    if "\x00" not in masked:
        return None
    collapsed: list[str] = []
    for t in re.findall(r"\x00|[a-z][a-z']*", masked.lower()):
        if t in _CUE_WORDS:
            continue
        t = t if t == "\x00" else stem(t)
        if t in _FILLER or (t == "\x00" and collapsed and collapsed[-1] == "\x00"):
            continue
        collapsed.append(t)
    return collapsed


_PEOPLE = frozenset("""
friend friends sister sisters brother brothers mom mum mother dad father parents wife husband
partner son daughter kids children boss manager colleague coworker neighbour neighbor roommate
flatmate cousin aunt uncle grandma grandmother grandpa grandfather niece nephew he she they his
her their him them girlfriend boyfriend fiance fiancee baby teacher doctor
""".split())


def people(sent: str) -> set[str]:
    """Who else a sentence is about ("my friend", "she"): a fact about
    someone else never contradicts a fact about the speaker."""
    return {w.lower() for w in A.words(sent) if w.lower() in _PEOPLE}


_OWN = re.compile(r"\b(?:i|i'm|i've|my|we|we're|our)\b", re.I)


def _plain_statement(text: str) -> bool:
    """Short, first-person, not a question or an exclamation of feeling."""
    body = A._SPEAKER_PREFIX.sub("", text).strip()
    ws = A.words(body)
    return (0 < len(ws) <= 10 and not body.endswith(("?", "!")) and bool(_OWN.search(body))
            and not ({w.lower() for w in ws} & _FEELING))


_FEELING = frozenset("""
feel feels felt love loving loved hope wish think thought glad happy sad excited thanks thank
appreciate miss wait can't cannot want wanna gonna sure agree right definitely totally
""".split())


_KEEP_PREPS = frozenset("by from at in on to with for".split())


def _seq(text: str) -> list[str]:
    """Content words plus the prepositions that frame them, in order, stemmed.

    Capitalised words are left out: names here are greetings ("Hey James"),
    and real names are values the other detectors compare.
    """
    out = []
    for w in A.words(A._SPEAKER_PREFIX.sub("", text)):
        low = w.lower()
        if w[0].isupper() and low not in ("i", "i'm", "i've"):
            continue
        if low in _CUE_WORDS or any(ch.isdigit() for ch in low):
            continue
        if low in _KEEP_PREPS or (low not in A.STOPWORDS and low not in _WEAK_ANCHORS and len(low) > 1):
            out.append(stem(low))
    return out


def term_swap(old: str, new_clauses: list[str], shared: set[str]) -> Optional[tuple[str, str, str]]:
    """One short phrase replaced in an otherwise identical short statement.

    "My commute is by car" / "I commute by train now instead" line up as
    ``commute by [car]`` / ``commute by [train]``. Both statements must be
    short, plain and first-person, the words around the swap must include
    the shared topic word, and the swapped phrases are one or two words.
    """
    if not _plain_statement(old):
        return None
    a = _seq(old)
    for c in new_clauses:
        if not _plain_statement(c) or re.search(r"\b(?:not|no|never)\b|n't\b", c, re.I):
            continue
        b = _seq(c)
        if not (2 <= len(a) <= 5 and 2 <= len(b) <= 5):
            continue
        p = 0
        while p < min(len(a), len(b)) and a[p] == b[p]:
            p += 1
        q = 0
        while q < min(len(a), len(b)) - p and a[-1 - q] == b[-1 - q]:
            q += 1
        kept = a[:p] + a[len(a) - q:]
        gone, came = a[p:len(a) - q], b[p:len(b) - q]
        if not (set(kept) & shared) or not (1 <= len(gone) <= 2 and 1 <= len(came) <= 2):
            continue
        if set(gone) & set(came) or all(w in _KEEP_PREPS for w in gone + came):
            continue
        return "term", " ".join(gone), " ".join(came)
    return None


def anchors(sent: str, vals: Values) -> set[str]:
    """Topic words: content terms that are not values, cues or filler."""
    # A name's last word stays a topic word when the name has several:
    # "Leeds University" and "Manchester University" are both universities.
    ent_words = {w for e in vals.ent for w in (e.split()[:-1] if len(e.split()) > 1 else e.split())}
    return {stem(t) for t in A.content_terms(A._SPEAKER_PREFIX.sub("", sent))
            if t not in _WEAK_ANCHORS and t not in ent_words and not any(ch.isdigit() for ch in t)
            and len(t) > 2}


# ---------------------------------------------------------------------------

@dataclass
class Conflict:
    older_id: int
    newer_id: int
    kind: str              # "slot" | "frame" | "update"
    detail: str            # e.g. "location: Pune -> Bangalore"
    confidence: float
    attribute: Optional[str] = None


@dataclass
class ConflictConfig:
    """Knobs for the write-time detectors."""

    enabled: bool = True
    frame: bool = True
    update: bool = True
    ended: bool = True            # "I quit X" / "I sold the X" ends an earlier "I ... X"
    negation: bool = True         # "I don't have a car anymore" negates an earlier "I have a car"
    candidates: int = 20          # earlier messages checked per update sentence
    min_confidence: float = 0.6
    vector_min_similarity: float = 0.55  # cosine that counts as "same topic"
    max_per_message: int = 3
    # Read side: how conflicts are shown on retrieved memories.
    show_min_confidence: float = 0.6
    show_per_memory: int = 2      # conflict markers per memory (0 hides them)
    quote_chars: int = 90         # longest quote of the other memory


def speaker_key(role: str, content: str, metadata: Optional[dict]) -> str:
    sp = (metadata or {}).get("speaker") or A.speaker_of(content)
    return f"{role}:{sp or ''}"


def detect(store, user_id: str, session_id: str, msg, speaker: str,
           config: ConflictConfig, embedder=None) -> list[Conflict]:
    """Frame and update-cue conflicts between ``msg`` and earlier messages."""
    out: list[Conflict] = []
    seen: set[int] = set()  # older messages already linked to this one
    frames_to_add: list[tuple[str, str]] = []
    for sent in A.sentences(A._SPEAKER_PREFIX.sub("", msg.content)):
        if sent.rstrip().endswith("?"):
            continue
        vals = sentence_values(sent, msg.created_at)
        if not vals.any() and not WORDING_CUE.search(sent):
            continue
        scs = scopes(sent)
        if scs and all(sc.hypothetical for sc in scs):
            continue  # "If I get the job, I'll move to Berlin" changes nothing yet
        hedged = any(sc.uncertain for sc in scs)
        if config.frame and not hedged:
            out += _frame_conflicts(store, user_id, msg, speaker, sent, seen, frames_to_add)
        if config.update and UPDATE_CUE.search(sent):
            found = _update_conflict(store, user_id, session_id, msg, speaker, sent, vals,
                                     seen, config, embedder, hedged)
            if found is not None:
                out.append(found)
                seen.add(found.older_id)
    if config.negation:
        out += _negation_conflicts(store, user_id, session_id, msg, speaker, seen, config)
    if config.ended:  # last, so a richer frame or update link to the same message wins
        out += _ended_conflicts(store, user_id, session_id, msg, speaker, seen, config)
    for fh, sent in frames_to_add:
        store.add_frame(user_id, session_id, fh, msg.id, speaker, sent, msg.created_at)
    out.sort(key=lambda c: -c.confidence)
    return out[: config.max_per_message]


def _frame_conflicts(store, user_id: str, msg, speaker: str, sent: str,
                     seen: set[int], frames_to_add: list[tuple[str, str]]) -> list[Conflict]:
    """Frame detector: an earlier clause with the identical frame and a different value.

    Frames are per clause: "I have 3 kids now, the baby arrived!" still
    matches "I have 2 kids". Each frame found is queued in ``frames_to_add``
    so later messages can match it; ``seen`` collects the linked messages.
    """
    out: list[Conflict] = []
    for part in clauses(sent):
        fh = frame(part)
        if not fh:
            continue
        frames_to_add.append((fh, part))
        pvals = sentence_values(part, msg.created_at)
        for row in store.frames_like(user_id, fh, speaker, msg.id):
            if row["message_id"] in seen:
                continue
            diff = values_conflict(sentence_values(row["sentence"], row["created_at"]), pvals)
            if diff:
                conf = 0.7 + (0.15 if UPDATE_CUE.search(sent) else 0.0)
                out.append(Conflict(row["message_id"], msg.id, "frame",
                                    f"{diff[1]} -> {diff[2]}", round(conf, 2)))
                seen.add(row["message_id"])
                break  # the most recent earlier statement is the one updated
    return out


@dataclass
class _UpdateCue:
    """What an update-cue sentence says, compared against each earlier sentence."""

    anchors: set[str]          # topic words that must be shared
    who: set[str]              # other people the sentence is about
    values: Values             # values in the clauses that carry the cue
    strong: bool               # "correction", "instead": a new value alone is enough
    cue_clauses: list[str]
    wording: bool = False      # a cue that can carry a change of wording with no value
    sent: str = ""
    hedged: bool = False       # "I think", "maybe": lowers the confidence


def _update_conflict(store, user_id: str, session_id: str, msg, speaker: str, sent: str,
                     vals: Values, seen: set[int], config: ConflictConfig,
                     embedder=None, hedged: bool = False) -> Optional[Conflict]:
    """Update-cue detector: the best earlier sentence on the same topic with a different value.

    A hedged sentence ("I think the meeting is at 5pm now") counts for less.
    """
    cue = _read_cue(sent, msg.created_at, vals)
    if cue is None:
        return None
    cue.hedged = hedged
    cand, sims = _update_candidates(store, user_id, session_id, sent, cue.anchors, config, embedder)
    cand = [i for i in cand if i != msg.id and i not in seen]
    if not cand:
        return None
    msgs = store.get_messages(cand)
    best: Optional[tuple[float, float, Conflict]] = None
    for i in cand:
        m = msgs.get(i)
        if m is None or not _said_before(m, msg) or speaker_key(m.role, m.content, m.metadata) != speaker:
            continue
        for osent in A.sentences(A._SPEAKER_PREFIX.sub("", m.content)):
            c = _update_pair(osent, m, msg.id, cue, sims.get(i), config)
            if c is None:
                continue
            key = (c.confidence, m.created_at)  # ties go to the latest earlier statement
            if best is None or key > best[:2]:
                best = (c.confidence, m.created_at, c)
    return best[2] if best is not None else None


def _read_cue(sent: str, ref: float, vals: Values) -> Optional[_UpdateCue]:
    """The parts of an update-cue sentence the detector compares, or None if it can't change anything."""
    strong = bool(STRONG_CUE.search(sent))
    wording = bool(WORDING_CUE.search(sent))
    # The changed value must sit in the clause that carries the cue:
    # "the party starts at 9pm instead", not "Wow Dave, ... now".
    cue_clauses = [c for c in clauses(sent) if UPDATE_CUE.search(c)]
    if any(ADDITIVE.search(c) for c in cue_clauses):
        return None  # "I'm also reading X now" adds a fact, it replaces nothing
    new_vals = Values()
    for c in cue_clauses:
        new_vals.update(clause_values(c, ref))
    anc = anchors(sent, vals)
    # With no value at all, only a strong cue can carry a change of
    # wording ("I commute by train now instead").
    if not anc or not (new_vals.any() or wording):
        return None
    return _UpdateCue(anc, people(sent), new_vals, strong, cue_clauses, wording, sent)


def _update_candidates(store, user_id: str, session_id: str, sent: str, anc: set[str],
                       config: ConflictConfig, embedder=None) -> tuple[list[int], dict[int, float]]:
    """Earlier messages sharing the topic words, plus vector neighbours and their similarity."""
    cand = store.fts_ranked(user_id, session_id, " ".join(sorted(anc)), config.candidates)
    sims: dict[int, float] = {}
    if embedder is not None:
        try:
            near = embedder.similar(store, user_id, session_id, sent, config.candidates)
        except Exception:  # keyword candidates still work without the model
            near = []
        for i, s in near:
            sims[i] = s
            if i not in cand:
                cand.append(i)
    return cand, sims


def _said_before(m, msg) -> bool:
    """``m`` was said before ``msg`` (same timestamp: the lower id came first)."""
    return m.created_at < msg.created_at or (m.created_at == msg.created_at and m.id < msg.id)


def _update_pair(osent: str, m, newer_id: int, cue: _UpdateCue, sim: Optional[float],
                 config: ConflictConfig) -> Optional[Conflict]:
    """A conflict between one earlier sentence ``osent`` (of message ``m``) and the cue, if any."""
    if osent.rstrip().endswith("?"):
        return None
    ovals = sentence_values(osent, m.created_at)
    shared = _same_thing(cue.anchors & anchors(osent, ovals), osent, cue.sent)
    if not shared or people(osent) != cue.who:
        return None
    diff = values_conflict(ovals, cue.values, cue.strong)
    if diff:
        conf = 0.4 + 0.1 * min(3, len(shared)) + (0.1 if cue.strong else 0.0)
    elif cue.wording:
        diff = term_swap(osent, cue.cue_clauses, shared)
        if not diff:
            return None
        conf = 0.6
    else:
        return None
    if sim is not None and sim >= config.vector_min_similarity:
        conf += 0.1
    if cue.hedged:
        conf -= 0.2
    conf = round(min(conf, 0.95), 2)
    if conf < config.min_confidence:
        return None
    return Conflict(m.id, newer_id, "update", f"{'/'.join(sorted(shared))}: {diff[1]} -> {diff[2]}", conf)


_PLAIN_MODIFIERS = frozenset("""
new old current usual main regular weekly daily monthly favourite favorite go-to first next
last own little big junior senior lead principal staff head chief assistant associate deputy
""".split())


def _modifier(sent: str, word: str) -> Optional[str]:
    """The content word right before ``word`` in ``sent`` ("piano" in "piano practice")."""
    raw = A.words(A._SPEAKER_PREFIX.sub("", sent))
    toks = [stem(w.lower()) for w in raw]
    for i, t in enumerate(toks):
        if t == word and i > 0:
            prev = toks[i - 1]
            if i > 1 and raw[i - 1][0].isupper():
                return None  # a name ("Leeds University"): a value, compared elsewhere
            if prev in A.STOPWORDS or prev in _WEAK_ANCHORS or prev in _PLAIN_MODIFIERS or prev.endswith("'s"):
                return None
            return prev
    return None


def _same_thing(shared: set[str], old: str, new: str) -> set[str]:
    """Shared topic words that name the same thing in both sentences.

    "Piano practice" and "swimming practice" share "practice" but are two
    different things: a shared word whose modifier differs on each side is
    dropped, unless the modifier is itself shared.
    """
    out = set()
    for w in shared:
        a, b = _modifier(old, w), _modifier(new, w)
        if a and b and a != b and a not in shared and b not in shared:
            continue
        out.add(w)
    return out


# "I quit The Drifters", "I stopped keto", "we sold the Mazda": the speaker
# ends something an earlier statement said was true now.
_ENDED = re.compile(
    r"\b(?:i|we)(?:'ve| have)?\s+(?:just\s+|finally\s+|already\s+)?"
    r"(quit|stopped|gave up(?: on)?|dropped out of|sold|traded in|got rid of|cancell?ed)\s+"
    r"(?:the\s+|my\s+|our\s+|doing\s+|being\s+(?:an?\s+)?)?"
    r"([A-Za-z][\w'\-]*(?-i:(?:\s+[A-Z][\w'\-]*)*))", re.I)
# "the Samsung died", "my bike got stolen": the thing itself ended.
_OBJ_ENDED = re.compile(
    r"\b(?:the|my|our)\s+([A-Za-z][\w'\-]*(?:\s+[A-Za-z][\w'\-]*)?)\s+"
    r"(died|broke(?: down)?|got stolen|was stolen|got written off|stopped working)\b", re.I)
_NOT_REAL = re.compile(r"\b(?:if|might|should|would|could|will|going to|gonna|want to|thinking|never|didn't|not)\b", re.I)
_PAST_MARK = re.compile(r"\b(?:was|were|did|had|used to|tried|went|ago|last|yesterday|once|in (?:19|20)\d\d)\b", re.I)


def _ended_terms(sent: str) -> Optional[tuple[str, set[str]]]:
    """``(verb, object stems)`` when ``sent`` ends something, else None."""
    m = _ENDED.search(sent)
    verb, obj = (m.group(1), m.group(2)) if m else (None, None)
    if m is None:
        m = _OBJ_ENDED.search(sent)
        verb, obj = (m.group(2), m.group(1)) if m else (None, None)
        if m is not None and {w.lower() for w in A.words(obj)} & _PEOPLE:
            return None  # "my dad retired" is about a person, not a thing the speaker had
    if not m or _NOT_REAL.search(sent[: m.start()]):
        return None
    terms = {stem(w) for w in A.content_terms(obj)
             if w not in _WEAK_ANCHORS and not any(ch.isdigit() for ch in w)}
    return (verb.lower(), terms) if terms else None


def _ends_this(osent: str, terms: set[str], who: set[str]) -> bool:
    """``osent`` says, in the present, something about ``terms`` that can be ended."""
    if osent.rstrip().endswith("?") or not _OWN.search(osent) or _PAST_MARK.search(osent):
        return False
    if _ENDED.search(osent) or people(osent) != who:
        return False
    return terms <= {stem(w.lower()) for w in A.words(osent)}


def _ended_conflict(store, user_id: str, session_id: str, msg, speaker: str, sent: str,
                    seen: set[int], config: ConflictConfig) -> Optional[Conflict]:
    """The latest earlier present-tense statement about the thing ``sent`` ends."""
    got = _ended_terms(sent)
    if got is None:
        return None
    verb, terms = got
    who = people(sent)
    cand = [i for i in store.fts_ranked(user_id, session_id, " ".join(sorted(terms)), config.candidates)
            if i != msg.id and i not in seen]
    msgs = store.get_messages(cand) if cand else {}
    hits = [m for m in msgs.values()
            if _said_before(m, msg) and speaker_key(m.role, m.content, m.metadata) == speaker
            and any(_ends_this(o, terms, who) for o in A.sentences(A._SPEAKER_PREFIX.sub("", m.content)))]
    if not hits:
        return None
    latest = max(hits, key=lambda m: (m.created_at, m.id))
    return Conflict(latest.id, msg.id, "update", f"{' '.join(sorted(terms))}: {verb}", 0.7)


def _ended_conflicts(store, user_id: str, session_id: str, msg, speaker: str,
                     seen: set[int], config: ConflictConfig) -> list[Conflict]:
    """Ending links for every sentence of ``msg`` (run after the other detectors)."""
    out: list[Conflict] = []
    for sent in A.sentences(A._SPEAKER_PREFIX.sub("", msg.content)):
        if sent.rstrip().endswith("?"):
            continue
        found = _ended_conflict(store, user_id, session_id, msg, speaker, sent, seen, config)
        if found is not None:
            out.append(found)
            seen.add(found.older_id)
    return out


# ---------------------------------------------------------------------------
# Negation: "I don't have a car anymore" after "I have a car"

# Words that say the negation is news, not a one-off remark: "I don't have
# a car anymore" updates a fact, "don't give up" or "I haven't talked to him
# in a while" does not. A negation needs one of these to count.
_NEG_NEWS = re.compile(r"\b(?:anymore|any more|any longer|no longer|after all|these days|nowadays|actually|"
                       r"turns out|now|stopped|quit|gave up)\b", re.I)
# Modal negations say what can't or won't happen, not what stopped being true.
_MODAL_NEG = re.compile(r"\b(?:won't|will not|can't|cannot|couldn't|wouldn't|shouldn't|mustn't)\b", re.I)


def _negated_terms(sc: Scope) -> set[str]:
    """Topic words of a negated clause, up to its post-cue ("... anymore, after the move")."""
    head = sc.plain.split(",")[0]
    return {stem(w) for w in A.content_terms(head)
            if w not in _WEAK_ANCHORS and not any(ch.isdigit() for ch in w) and len(w) > 1}


def _negates(osent: str, terms: set[str], who: set[str]) -> bool:
    """``osent`` asserts, in the present, every one of ``terms`` about the same people."""
    if osent.rstrip().endswith("?") or _PAST_MARK.search(osent) or people(osent) != who:
        return False
    if is_negated(osent) or any(sc.hypothetical for sc in scopes(osent)):
        return False
    return terms <= {stem(w.lower()) for w in A.words(osent)}


def _negation_conflict(store, user_id: str, session_id: str, msg, speaker: str, sc: Scope,
                       seen: set[int], config: ConflictConfig) -> Optional[Conflict]:
    """The latest earlier statement that the negated clause ``sc`` contradicts."""
    if not _NEG_NEWS.search(sc.text) or _MODAL_NEG.search(sc.text) or not _OWN.search(sc.text):
        return None
    terms = _negated_terms(sc)
    if not terms:
        return None
    best = _latest_negated(store, user_id, session_id, msg, speaker, terms, people(sc.text), seen, config)
    conf = 0.85 - (0.2 if sc.uncertain else 0.0)
    if best is None or conf < config.min_confidence:
        return None
    return Conflict(best.id, msg.id, "negation", f"{'/'.join(sorted(terms))}: stated -> negated", round(conf, 2))


def _latest_negated(store, user_id: str, session_id: str, msg, speaker: str, terms: set[str],
                    who: set[str], seen: set[int], config: ConflictConfig):
    """The latest earlier message by ``speaker`` that asserts all of ``terms``, or None."""
    cand = [i for i in store.fts_ranked(user_id, session_id, " ".join(sorted(terms)), config.candidates)
            if i != msg.id and i not in seen]
    msgs = store.get_messages(cand)
    best = None
    for i in cand:
        m = msgs.get(i)
        if m is None or not _said_before(m, msg) or speaker_key(m.role, m.content, m.metadata) != speaker:
            continue
        if best is not None and m.created_at <= best.created_at:
            continue
        if any(_negates(o, terms, who) for o in A.sentences(A._SPEAKER_PREFIX.sub("", m.content))):
            best = m
    return best


def _negation_conflicts(store, user_id: str, session_id: str, msg, speaker: str,
                        seen: set[int], config: ConflictConfig) -> list[Conflict]:
    """Negation links for every negated, asserted clause of ``msg`` about the speaker."""
    out: list[Conflict] = []
    for sent in A.sentences(A._SPEAKER_PREFIX.sub("", msg.content)):
        if sent.rstrip().endswith("?"):
            continue
        for sc in scopes(sent):
            if not sc.negated or not sc.asserted:
                continue
            found = _negation_conflict(store, user_id, session_id, msg, speaker, sc, seen, config)
            if found is not None:
                out.append(found)
                seen.add(found.older_id)
    return out


# Attributes with their own extraction rule; any other attribute comes from
# the generic "my <thing> is <value>" pattern, which is noisier.
KNOWN_ATTRIBUTES = frozenset("name age location job employer diet allergy likes dislikes relationship "
                             "intolerance medication accessibility".split())


def slot_conflict_confidence(attribute: str, old: str, new: Optional[str]) -> float:
    """How sure a superseded slot is a real update, not an extraction slip.

    "My address is 12 Baker Street" -> "my address is 5 Elm Road" is solid;
    "my family is my motivation" -> "my family is awesome" is two opinions.
    A generic attribute counts when both values look like values: a name, a
    number, or a short phrase with no filler words.
    """
    if attribute in KNOWN_ATTRIBUTES or new is None:
        return 0.9

    def value_like(v: str) -> bool:
        ws = A.words(v)
        if any(w[0].isupper() or w[0].isdigit() for w in ws):
            return True
        return 0 < len(ws) <= 2 and not any(w.lower() in A.STOPWORDS for w in ws)

    return 0.75 if value_like(old) and value_like(new) else 0.5


def snippet(text: str, limit: int = 90) -> str:
    """A short, verbatim quote of a memory for a conflict marker."""
    body = text.strip()
    if len(body) <= limit:
        return body
    cut = body[:limit].rsplit(" ", 1)[0]
    return cut + " ..."
