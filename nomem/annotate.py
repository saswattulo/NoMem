"""Deterministic, LLM-free annotation of a message.

Every function here is a rule, a pattern or a hash: no model, no network, no
randomness. The output is stored *beside* the verbatim message (never instead
of it), so a wrong annotation can cost a little ranking quality but can never
corrupt or lose what the user actually said.

- :func:`entities`    capitalised spans, acronyms, numbers with units
- :func:`keyphrases`  RAKE-style content-word phrases
- :func:`parse_times` "yesterday", "two weeks ago", "7 May 2023", "last Friday"
- :func:`extract_slots` first-person facts as (subject, attribute, value)
- :func:`importance`  a feature score in [0, 1]
- :func:`simhash` / :func:`norm_hash`  near-duplicate and exact-duplicate keys
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional

from . import textnorm as T
from .scope import Scope, scopes

# ---------------------------------------------------------------------------
# Tokenising

STOPWORDS = frozenset("""
a about above after again against all am an and any are aren't as at be because
been before being below between both but by can can't cannot could couldn't did
didn't do does doesn't doing don't down during each few for from further get got
had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's
its itself just let's me more most mustn't my myself no nor not now of off on once
only or other ought our ours ourselves out over own really same shan't she she'd
she'll she's should shouldn't so some such than that that's the their theirs them
themselves then there there's these they they'd they'll they're they've this those
through to too under until up us very was wasn't we we'd we'll we're we've were
weren't what what's when when's where where's which while who who's whom why why's
will with won't would wouldn't yeah yes you you'd you'll you're you've your yours
yourself yourselves also oh ok okay hey hi hello thanks thank wow lol well like
going go went gonna sure great good nice cool awesome thing things lot lots much
many something anything everything one ones did do does done make made know think
""".split())

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def words(text: str) -> list[str]:
    """Words of any script (:func:`nomem.textnorm.words`), after NFKC and with
    zero-width characters removed."""
    return T.words(T.clean(text))


def content_terms(text: str) -> list[str]:
    """Lower-cased non-stopword terms."""
    return [w.lower() for w in words(text) if w.lower() not in STOPWORDS and len(w) > 1]


def sentences(text: str) -> list[str]:
    return [s for s in _SENT_SPLIT.split(text.strip()) if s]


# A question about what the assistant itself said earlier ("the restaurant you
# recommended", "in our last chat ..."): its answer sits in an assistant turn,
# not in the user's question that prompted it. Past tense only, so a request
# ("can you suggest ...") doesn't count, and "remind me" or "we talked about"
# alone don't either: "remind me what my sister's name is" asks for the user's
# own words.
_ASKS_ASSISTANT = re.compile(
    r"\byou(?:'ve| have| had)?\s+(?:\w+\s+)?(?:recommended|suggested|mentioned|said|told|gave|"
    r"provided|listed|shared|described|explained|wrote|offered|proposed|named|included|"
    r"came up with|pointed out|showed|made|created)\b"
    r"|\b(?:did|didn't) you\s+(?:\w+\s+)?(?:recommend|suggest|mention|say|tell|give|provide|list|share|"
    r"describe|explain|write|offer|propose|name|include|come up with|point out|show|make|create)\b"
    r"|\b(?:our|the|that)\s+(?:previous|last|earlier|past)\s+(?:conversation|chat|discussion|exchange)\b",
    re.I)


def asks_about_assistant(query: str) -> bool:
    """Does ``query`` ask about something the assistant said earlier?"""
    return bool(_ASKS_ASSISTANT.search(query))


# ---------------------------------------------------------------------------
# Entities

_COMMON_CAPS = frozenset("""
i i'm i've i'll i'd the a an and but so oh hey hi hello yes no yeah wow thanks
thank that this it what when where who why how my we you they he she just
really well ok okay sure great good nice cool awesome congrats congratulations
monday tuesday wednesday thursday friday saturday sunday
january february march april may june july august september october november december
""".split())
# Capitals and letters of the cased European scripts (Latin, Greek,
# Cyrillic), so "José" and "Málaga" are whole names. On ASCII text these are
# exactly ``[A-Z]`` and ``[a-zA-Z]``.
_UPPER = T.char_class(str.isupper, 0x530)
_LETTER = T.char_class(str.isalpha, 0x530) + T.MARKS
_NAME = f"[{_UPPER}][{_LETTER}'\\-]+"
_CAP_SPAN = re.compile(rf"\b({_NAME}(?:\s+(?:of|the|de|van|von|&)?\s*{_NAME})*)")
_ACRONYM = re.compile(r"\b[A-Z]{2,}[A-Z0-9+]*\b")
_NUMBER = re.compile(r"(?:[$£€]\s?)?\b\d[\d,.]*\s?(?:%|k|m|bn|dollars|euros|pounds|years?|kg|km|miles)?\b")
_SPEAKER_PREFIX = re.compile(r"^\s*([A-Z][\w'\-]*(?: [A-Z][\w'\-]*)?):\s+")
_POSSESSIVE = re.compile(r"['\u2019]s$")


def entities(text: str) -> list[str]:
    """Named-thing candidates, lower-cased and de-duplicated, in order."""
    out: list[str] = []
    body = T.deconfuse(_SPEAKER_PREFIX.sub("", T.clean(text)))
    for span in _CAP_SPAN.findall(body):
        span = span.strip(" '")
        # The name regex allows an apostrophe mid-name (O'Brien), which also
        # swallows an English possessive ("Caroline's" -> "Caroline"); a
        # question like "What is Caroline's identity?" must produce the same
        # entity as a statement mentioning "Caroline", or the entity and
        # carry-over rankers never match a possessive question to its answer.
        if len(span) > 2:
            span = _POSSESSIVE.sub("", span)
        first = span.split()[0].lower()
        if first in _COMMON_CAPS and len(span.split()) == 1:
            continue
        if first in _COMMON_CAPS:
            span = " ".join(span.split()[1:])
        if span and span.lower() not in STOPWORDS:
            out.append(span.lower())
    out += [a.lower() for a in _ACRONYM.findall(body)]
    seen: set[str] = set()
    return [e for e in out if not (e in seen or seen.add(e))]


def numbers(text: str) -> list[str]:
    return [n.strip() for n in _NUMBER.findall(text) if n.strip()]


# ---------------------------------------------------------------------------
# Keyphrases (RAKE-style: runs of content words between stopwords/punctuation)

# A word (letters, digits, marks, ' and -) or one other non-space character.
_PHRASE_TOKEN = re.compile(rf"(?:[^\W_]|[{T.MARKS}'\-])+|\S")


def keyphrases(text: str, max_words: int = 3, limit: int = 8) -> list[str]:
    phrases: list[str] = []
    run: list[str] = []
    for tok in _PHRASE_TOKEN.findall(_SPEAKER_PREFIX.sub("", T.clean(text))):
        low = tok.lower()
        if not tok[0].isalnum() or low in STOPWORDS or len(low) < 2:
            if run:
                phrases.append(" ".join(run[:max_words]))
            run = []
        else:
            run.append(low)
    if run:
        phrases.append(" ".join(run[:max_words]))
    # longer phrases first (more specific), then keep order
    seen: set[str] = set()
    uniq = [p for p in phrases if not (p in seen or seen.add(p))]
    uniq.sort(key=lambda p: -len(p.split()))
    return uniq[:limit]


# ---------------------------------------------------------------------------
# Time expressions -> (start, end) epoch ranges, anchored to the message time

_MONTH_RE = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"


def parse_times(text: str, ref: float) -> list[tuple[float, float]]:
    """Time ranges a message talks about, resolved against its timestamp ``ref``.

    The rules live in :mod:`nomem.temporal`, which also writes the resolved
    dates into rendered memories, so the time index and the text agree.
    """
    from .temporal import find
    seen: set = set()
    out = []
    for t in find(text, ref):
        r = (t.t_start, t.t_end)
        if not (r in seen or seen.add(r)):
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Slot facts: first-person statements -> (subject, attribute, value)

@dataclass(frozen=True)
class Slot:
    subject: str
    attribute: str
    value: str
    multi: bool = False      # several values may hold at once (likes, allergies)
    negated: bool = False    # "I no longer like X" closes a "likes: X" slot
    uncertain: bool = False  # hedged ("I think", "maybe"): never closes a slot on its own


_VALUE = r"([^.,;!?\n]{2,60}?)(?=\s+(?:and|but|because|since|so|which|who|now|anymore|these days|nowadays|at|for|with|last|this|next|yesterday|today|tomorrow|recently|ago|on|in \d{4})\b|[.,;!?\n]|$)"
# Medicine names by their usual endings, plus a few plain-word ones.
_DRUG = (r"((?:[a-z]{3,}(?:in|ine|ol|ide|pril|sartan|statin|mab|azole|cillin|pam|lam|profen|mycin|cycline|dipine|xetine))"
         r"|blood thinners|antidepressants|antibiotics|steroids|the pill)\b(?!\s+(?:class|classes|lessons?|courses?)\b)")
_JOINED = r"\bi(?:'ve| have)?\s+(?:just\s+|recently\s+)?(?:joined|started at|started working at)\s+" + _VALUE
_SINGLE_PATTERNS = [
    (r"\bmy name is\s+" + _VALUE, "name"),
    (r"\b(?:i'm|i am)\s+(\d{1,3})\s+years?\s+old\b", "age"),
    (r"\bi\s+(?:now\s+)?(?:live|am living|'m living|reside)\s+in\s+" + _VALUE, "location"),
    (r"\bi(?:'ve| have)?\s+(?:just\s+)?(?:moved|relocated)\s+to\s+" + _VALUE, "location"),
    (r"\bi(?:'m| am)\s+(?:now\s+)?(?:based|living)\s+in\s+" + _VALUE, "location"),
    (r"\bi\s+(?:now\s+)?work\s+(?:as)\s+(?:an?\s+)?" + _VALUE, "job"),
    (r"\bi(?:'m| am)\s+(?:now\s+)?(?:working\s+)?as\s+(?:an?\s+)?" + _VALUE, "job"),
    (r"\bmy job is\s+(?:an?\s+)?" + _VALUE, "job"),
    (r"\bi\s+(?:now\s+)?work(?:\s+as\s+(?:an?\s+)?[a-z]+)?\s+(?:at|for)\s+" + _VALUE, "employer"),
    (r"\bi(?:'m| am)\s+(?:a\s+)?(vegetarian|vegan|pescatarian|keto)\b", "diet"),
    (r"\bi(?:'ve| have)?\s+(?:started|begun|gone back to)\s+eating\s+"
     r"(meat|chicken|fish|pork|beef|dairy)\b", "diet"),
    (_JOINED, "employer"),
    (r"\bi(?:'m| am)\s+(?:now\s+)?(single|engaged|married|divorced|separated|widowed)"
     r"(?=\s*(?:now\b|again\b|$|[.,;!?]))", "relationship"),
    (r"\b(?:i|we)\s+(?:just\s+|finally\s+)?got\s+(engaged|married|divorced)\b", "relationship"),
    (r"\bmy\s+(?:new\s+)?(?:favou?rite\s+)?([a-z]+(?:\s[a-z]+)?)\s+is\s+(?:called\s+|named\s+)?" + _VALUE, None),
]
_MULTI_PATTERNS = [
    (r"\bi(?:'m| am)\s+(?:severely\s+|very\s+|really\s+|mildly\s+)?allergic\s+to\s+" + _VALUE, "allergy"),
    (r"\bi\s+(?:really\s+|absolutely\s+)?(?:love|like|enjoy|adore|prefer)\s+" + _VALUE, "likes"),
    (r"\bi\s+(?:really\s+)?(?:hate|dislike|can't stand|cannot stand)\s+" + _VALUE, "dislikes"),
    (r"\bi(?:'m| am)\s+(?:severely\s+|very\s+|mildly\s+)?((?:lactose|gluten|dairy|fructose|histamine|wheat)"
     r"[- ]intolerant|coeliac|celiac)\b", "intolerance"),
    (r"\bi(?:'m| am)\s+(?:severely\s+|very\s+|mildly\s+)?intolerant\s+to\s+" + _VALUE, "intolerance"),
    (r"\bi(?:'m| am)\s+(?:on|taking)\s+" + _DRUG, "medication"),
    (r"\bi\s+take\s+" + _DRUG, "medication"),
    (r"\bi\s+use\s+(?:a\s+|an\s+)?(wheelchair|hearing aids?|cane|walking stick|walker|mobility scooter|"
     r"screen reader|crutches)\b", "accessibility"),
    (r"\bi(?:'m| am)\s+(deaf|blind|partially sighted|hard of hearing|colou?r ?blind|dyslexic)\b", "accessibility"),
]
# Slots where a wrong answer can hurt: a negated or changed value is always
# shown as a conflict, and a hedged mention is still recorded.
SAFETY_ATTRIBUTES = frozenset("allergy intolerance medication diet accessibility".split())
# Patterns whose value must be a name ("I joined Stripe", not "I joined a gym").
_NAME_ONLY = frozenset({_JOINED})
_NEG_LIKE = re.compile(r"\bi\s+(?:don't|do not|no longer|don't really|stopped)\s+(?:like|love|enjoy|liking|eating|drinking)\s+" + _VALUE)
_NEG_BEFORE = re.compile(r"\b(?:not|n't|never|no longer)\b[^.]{0,12}$")
_GENERIC_ATTR_BLOCK = frozenset("""
day week life time point goal question guess bad fault pleasure turn idea plan way
thing problem issue dream hope pick favorite favourite god heart mind work job name
""".split())


def _clean_value(v: str) -> str:
    v = v.strip(" '\"")
    v = re.sub(r"^(?:the|a|an|my)\s+", "", v, flags=re.I)
    return v


def speaker_of(text: str) -> Optional[str]:
    """``"Caroline: ..."`` -> ``"Caroline"`` (transcripts that prefix the speaker)."""
    m = _SPEAKER_PREFIX.match(text)
    if not m or m.group(1).lower() in _NOT_SPEAKERS:
        return None
    return m.group(1)


# Words that end in a colon at the start of a message without naming anyone.
_NOT_SPEAKERS = frozenset("""
correction update note reminder edit ps fyi btw news important update todo question
answer tip warning also actually ok okay so well
""".split())


def extract_slots(text: str, subject: str = "user") -> list[Slot]:
    """First-person facts. Conservative by design: precision over recall.

    Each clause is read with its scope cues (:mod:`nomem.scope`): a
    hypothetical clause or one about someone else gives no fact, a negated
    one gives *negated* slots ("I don't work at Google anymore" closes
    ``employer: Google``), and a hedged one gives facts marked uncertain.
    """
    body = _SPEAKER_PREFIX.sub("", T.clean(text))
    out: list[Slot] = []
    for sent in sentences(body):
        if sent.rstrip().endswith("?"):
            continue  # questions are not statements of fact
        for sc in scopes(sent):
            if sc.hypothetical or sc.other:
                continue
            if sc.negated:
                out += _negated_slots(sc, sent, subject)
            else:
                out += _asserted_slots(sc, sent, subject)
    seen: set = set()
    return [s for s in out if not ((s.attribute, s.value.lower(), s.negated) in seen
                                   or seen.add((s.attribute, s.value.lower(), s.negated)))]


def _pattern_slots(low: str, sent: str, subject: str) -> list[tuple[Slot, re.Match]]:
    """Every slot the patterns read in ``low`` (a lower-cased clause), with its match."""
    out: list[tuple[Slot, re.Match]] = []
    for pattern, attr in _SINGLE_PATTERNS + _MULTI_PATTERNS:
        multi = (pattern, attr) in _MULTI_PATTERNS
        for m in re.finditer(pattern, low):
            if attr is None:
                a, v = m.group(1).strip(), m.group(2)
                if a in _GENERIC_ATTR_BLOCK or a in STOPWORDS:
                    continue
                attr_name = a.replace(" ", "_")
            else:
                attr_name, v = attr, m.group(1)
            v = _clean_value(_restore_case(sent, v))
            if not v or len(v.split()) > 6 or (pattern in _NAME_ONLY and not v[0].isupper()):
                continue
            out.append((Slot(subject, attr_name, v, multi=multi), m))
    return out


def _asserted_slots(sc: Scope, sent: str, subject: str) -> list[Slot]:
    low = sc.text.lower()
    out = []
    for sl, m in _pattern_slots(low, sent, subject):
        if _NEG_BEFORE.search(low[max(0, m.start() - 12): m.start() + 6]):
            continue
        if sc.uncertain and sl.attribute not in SAFETY_ATTRIBUTES:
            continue  # "I think I live in Leeds" is not a fact to store
        out.append(Slot(sl.subject, sl.attribute, sl.value, sl.multi, uncertain=sc.uncertain))
    return out


# After a negated value only a post-cue may follow: "I don't use a wheelchair
# anymore" closes the wheelchair, "I don't use a wheelchair at home" doesn't.
_NEG_TAIL = re.compile(r"^\s*(?:[,.;!]|now\b|again\b|since\b|either\b|$)")


def _negated_slots(sc: Scope, sent: str, subject: str) -> list[Slot]:
    if sc.episodic:
        return []  # "I didn't drink coffee this morning" changes no standing fact
    out = [Slot(subject, "likes", _clean_value(m.group(1)), multi=True, negated=True, uncertain=sc.uncertain)
           for m in _NEG_LIKE.finditer(sc.text.lower())]
    for sl, m in _pattern_slots(sc.plain, sent, subject):
        if _NEG_TAIL.match(sc.plain[m.end():]):
            out.append(Slot(sl.subject, sl.attribute, sl.value, sl.multi, negated=True, uncertain=sc.uncertain))
    return out


def _restore_case(original: str, lowered_value: str) -> str:
    i = original.lower().find(lowered_value)
    return original[i:i + len(lowered_value)] if i >= 0 else lowered_value


# ---------------------------------------------------------------------------
# Importance (replaces the "rate this memory 1-10" LLM call)

_CUES = re.compile(r"\b(remember|important|never|always|allergic|allergy|birthday|anniversary|"
                   r"deadline|password|address|diagnosed|married|divorced|pregnant|promoted|"
                   r"moved|started|quit|graduated|passed away|died|born|favou?rite|prefer)\b", re.I)
_FILLER = re.compile(r"^\W*(ok(ay)?|thanks?( you)?|thank you|nice|cool|great|sure|yes|no|yeah|lol|"
                     r"haha|wow|hi|hello|hey|bye|got it|sounds good)\W*$", re.I)
_FIRST_PERSON = re.compile(r"\b(i|i'm|i've|i'd|my|me|mine)\b", re.I)


def importance(text: str, slots: Optional[list[Slot]] = None, ents: Optional[list[str]] = None) -> float:
    body = _SPEAKER_PREFIX.sub("", text).strip()
    if not body or _FILLER.match(body):
        return 0.0
    score = 0.2
    if _FIRST_PERSON.search(body):
        score += 0.1
    if slots:
        score += 0.3
    if _CUES.search(body):
        score += 0.2
    score += min(0.15, 0.05 * len(ents or []))
    if numbers(body):
        score += 0.05
    if body.endswith("?"):
        score -= 0.1
    n = len(words(body))
    if n < 4:
        score -= 0.1
    return round(max(0.0, min(1.0, score)), 3)


# ---------------------------------------------------------------------------
# Duplicate keys

def _hash_tokens(text: str) -> list[str]:
    """Case-folded words for the duplicate keys; unspaced scripts as character
    pairs. On ASCII text: the lower-cased words."""
    return T.words(T.segment(T.fold(_SPEAKER_PREFIX.sub("", text))))


def _fallback_text(text: str) -> str:
    """Normalised text with no words in it (emoji, symbols), spaces collapsed."""
    return " ".join(T.fold(_SPEAKER_PREFIX.sub("", text)).split())


def norm_hash(text: str) -> str:
    """Exact-duplicate key: the normalised words, or the normalised text when
    it has none, so two different emoji-only messages don't share a key."""
    norm = " ".join(_hash_tokens(text)) or _fallback_text(text)
    return hashlib.blake2b(norm.encode(), digest_size=8).hexdigest()


def simhash(text: str, bits: int = 64) -> int:
    """64-bit SimHash over word 2-shingles (signed, so it fits SQLite INTEGER).

    Text without words is shingled by character 3-grams instead, so it gets
    its own key rather than the one every empty token list shares.
    """
    toks = _hash_tokens(text)
    if toks:
        shingles = [" ".join(toks[i:i + 2]) for i in range(max(1, len(toks) - 1))]
    else:
        raw = _fallback_text(text)
        shingles = [raw[i:i + 3] for i in range(max(1, len(raw) - 2))]
    acc = [0] * bits
    for sh in shingles:
        h = int.from_bytes(hashlib.blake2b(sh.encode(), digest_size=8).digest(), "big")
        for b in range(bits):
            acc[b] += 1 if (h >> b) & 1 else -1
    v = sum(1 << b for b in range(bits) if acc[b] > 0)
    return v - (1 << 64) if v >= (1 << 63) else v


# The keys of a message with no words. Before 0.7 every message without
# ASCII words (all Hindi, Japanese or emoji turns) got these, so stores
# written then hold many unrelated messages under them: they never count as
# duplicates (see ``Retriever._same``).
EMPTY_HASH = hashlib.blake2b(b"", digest_size=8).hexdigest()
EMPTY_SIMHASH = simhash("")


def hamming(a: int, b: int) -> int:
    return bin((a ^ b) & ((1 << 64) - 1)).count("1")


# ---------------------------------------------------------------------------

@dataclass
class Annotation:
    entities: list[str]
    keyphrases: list[str]
    times: list[tuple[float, float]]
    slots: list[Slot]
    importance: float
    norm_hash: str
    simhash: int


# Entities, facts, dates and keyphrases come from the first ANNOTATE_CHARS
# characters only, so a pasted document can't hold up a write. The whole text
# is still stored, keyword-indexed and hashed.
ANNOTATE_CHARS = 65536


def annotate(text: str, ref_time: float, subject: str = "user") -> Annotation:
    head = text[:ANNOTATE_CHARS]
    ents = entities(head)
    sl = extract_slots(head, subject)
    return Annotation(
        entities=ents,
        keyphrases=keyphrases(head),
        times=parse_times(head, ref_time),
        slots=sl,
        importance=importance(head, sl, ents),
        norm_hash=norm_hash(text),
        simhash=simhash(text),
    )
