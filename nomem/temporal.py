"""Rule-based temporal reasoning: relative dates resolved against a message's time.

"I went to the support group yesterday", said on 8 May 2023, is about
7 May 2023. A reader shown that turn weeks later has to do that arithmetic
itself, and often gets it wrong or gives up. Mem0 asks an LLM to rewrite such
facts with absolute dates; NoMem does it with rules, at no cost, and keeps the
verbatim text:

    >>> dated("I went to the support group yesterday.", ts_of_8_may_2023)
    'I went to the support group yesterday (7 May 2023).'

:func:`find` returns every time expression in a text with the character span
it covers, the epoch range it resolves to, and a human label for that range.
:func:`annotate.parse_times` (the ``times`` index used by the time ranker) is
built on it, so what is shown and what is searched always agree.

A month or day named without a year ("in March", "May 7") is indexed in the
message's year but not labelled: whether it means the last one or the next
one depends on tense, and a wrong year shown to the reader is worse than none.

A weekday without "last" or "next" ("on Friday", "See you Friday!") is
resolved by the tense of its sentence: plans point forward, retold events
back, and a bare weekday with no clear tense is left unlabelled.

Everything is a regular expression plus calendar arithmetic. Ranges are in
local time, like the dates NoMem prints. Expressions whose anchor is another
event ("two days later", "the week after the party") are not resolved: their
anchor is not the message time, and guessing it would put a wrong date in
front of the reader.
"""

from __future__ import annotations

import re
from functools import lru_cache
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

__all__ = ["TimeRef", "find", "dated", "asks_when"]

_MONTH_NAMES = "january february march april may june july august september october november december".split()
_MONTHS = {m: i for i, m in enumerate(_MONTH_NAMES, 1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_WEEKDAY_NAMES = "monday tuesday wednesday thursday friday saturday sunday".split()
_WEEKDAYS = {d: i for i, d in enumerate(_WEEKDAY_NAMES)}
_NUMWORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
             "few": 3, "a few": 3, "couple of": 2, "a couple of": 2, "couple": 2, "a couple": 2,
             "several": 4}
_VAGUE = {"few", "a few", "several", "couple", "a couple", "couple of", "a couple of"}
_SEASONS = {"spring": (3, 5), "summer": (6, 8), "fall": (9, 11), "autumn": (9, 11), "winter": (12, 2)}

_MONTH_RE = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
             r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DAY_RE = r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
# Short forms ("last Fri", "last Tues."). "sat", "sun" and "wed" are words too
# ("we sat on the sun deck"), so they only count after "last"/"next".
_DAY_ABBR_RE = r"(mon|tues?|thu(?:rs?)?|fri)"
_DAY_ABBR_LN_RE = r"(mon|tues?|wed|thu(?:rs?)?|fri|sat|sun)"
_DAY_ABBR = {"mon": 0, "tue": 1, "tues": 1, "wed": 2, "thu": 3, "thur": 3, "thurs": 3, "fri": 4,
             "sat": 5, "sun": 6}
_UNIT_RE = r"(day|week|month|year|weekend)s?"
_NUM_RE = (r"(\d+|a couple of|a couple|couple of|couple|a few|few|several|an|a|one|two|three|four|five|"
           r"six|seven|eight|nine|ten|eleven|twelve)")
_SEASON_RE = r"(spring|summer|fall|autumn|winter)"


@dataclass(frozen=True)
class TimeRef:
    """One time expression found in a text."""

    start: int          # character span of the expression in the text
    end: int
    phrase: str
    t_start: float      # epoch range it resolves to
    t_end: float
    label: str          # "7 May 2023", "the week before 8 May 2023", "May 2023", ...
    relative: bool      # True if the message time was needed to resolve it


# -- calendar helpers --------------------------------------------------------

def _fmt_day(d: datetime) -> str:
    return f"{d.day} {_MONTH_NAMES[d.month - 1].title()} {d.year}"


def _fmt_month(y: int, m: int) -> str:
    return f"{_MONTH_NAMES[m - 1].title()} {y}"


def _day0(d: datetime) -> datetime:
    return d.replace(hour=0, minute=0, second=0, microsecond=0)


def _days(a: datetime, n: int = 1) -> tuple[float, float]:
    a = _day0(a)
    return a.timestamp(), (a + timedelta(days=n)).timestamp() - 1


def _month_range(y: int, m: int, months: int = 1) -> tuple[float, float]:
    end_m = m - 1 + months
    return (datetime(y, m, 1).timestamp(),
            datetime(y + end_m // 12, end_m % 12 + 1, 1).timestamp() - 1)


def _add_months(y: int, m: int, n: int) -> tuple[int, int]:
    k = m - 1 + n
    return y + k // 12, k % 12 + 1


def _monday(d: datetime) -> datetime:
    return _day0(d) - timedelta(days=d.weekday())


def _week(d: datetime) -> tuple[float, float, str]:
    mon = _monday(d)
    a, b = _days(mon, 7)
    return a, b, f"week of {_fmt_day(mon)}"


def _weekend(d: datetime) -> tuple[float, float, str]:
    sat = _monday(d) + timedelta(days=5)
    a, b = _days(sat, 2)
    sun = sat + timedelta(days=1)
    if sat.month == sun.month:
        label = f"weekend of {sat.day}-{sun.day} {_MONTH_NAMES[sat.month - 1].title()} {sat.year}"
    else:
        label = f"weekend of {_fmt_day(sat)}"
    return a, b, label


def _year(y: int) -> tuple[float, float, str]:
    return datetime(y, 1, 1).timestamp(), datetime(y + 1, 1, 1).timestamp() - 1, str(y)


def _month(y: int, m: int) -> tuple[float, float, str]:
    a, b = _month_range(y, m)
    return a, b, _fmt_month(y, m)


def _season(name: str, y: int) -> tuple[float, float, str]:
    """``name`` of year ``y``; winter runs December of ``y`` into February."""
    m0, _ = _SEASONS[name]
    a, b = _month_range(y, m0, 3)
    label = f"winter {y}-{str(y + 1)[2:]}" if name == "winter" else f"{name} {y}"
    return a, b, label


def _season_of(d: datetime) -> tuple[str, int]:
    """(season, its year) that ``d`` falls in."""
    for name, (m0, m1) in _SEASONS.items():
        if name == "autumn":
            continue
        if m0 <= m1 and m0 <= d.month <= m1:
            return name, d.year
    return "winter", d.year if d.month == 12 else d.year - 1


def _num(s: str) -> int:
    return int(s) if s.isdigit() else _NUMWORDS[s]


def _shifted(now: datetime, unit: str, k: int) -> tuple[float, float, str]:
    """The ``unit`` that lies ``k`` units from ``now`` (k<0: past)."""
    if unit == "day":
        d = now + timedelta(days=k)
        a, b = _days(d)
        return a, b, _fmt_day(d)
    if unit == "week":
        return _week(now + timedelta(weeks=k))
    if unit == "weekend":
        return _weekend(now + timedelta(weeks=k))
    if unit == "month":
        return _month(*_add_months(now.year, now.month, k))
    return _year(now.year + k)


def _safe_date(y: int, m: int, d: int) -> Optional[datetime]:
    try:
        return datetime(y, m, d)
    except ValueError:
        return None


# -- the rules ---------------------------------------------------------------

# Each rule: compiled pattern, resolver(match, now) -> (t_start, t_end, label, relative) or None.
_RULES: list = []


def _rule(pattern: str, needs: str = ""):
    """Register a rule. Patterns run on ASCII-lower-cased text (faster than
    ``re.I``); ``needs`` names a cheap per-text check (see :func:`find`) that must
    hold for the rule to be worth running at all."""
    rx = re.compile(pattern)

    def deco(fn):
        _RULES.append((rx, fn, needs))
        return fn
    return deco


def _m(s: str) -> int:
    s = s.lower()
    return _MONTHS[s[:4] if s.startswith("sept") else s[:3]]


@_rule(r"\b(?:the\s+)?day\s+before\s+yesterday\b")
def _r_day_before_yesterday(m, now):
    d = now - timedelta(days=2)
    return (*_days(d), _fmt_day(d), True)


@_rule(r"\b(?:the\s+)?day\s+after\s+tomorrow\b")
def _r_day_after_tomorrow(m, now):
    d = now + timedelta(days=2)
    return (*_days(d), _fmt_day(d), True)


# Looked for in the 64 characters before "yesterday" only: searching the whole
# prefix made every mention cost the length of the text (quadratic).
_LIKE_YESTERDAY = re.compile(r"\blike\s+(?:it\s+was\s+)?(?:just\s+)?$", re.I)


@_rule(r"\b(yesterday|last\s+night|today|tonight|this\s+(?:morning|afternoon|evening)|"
       r"earlier\s+today|tomorrow(?:\s+(?:morning|afternoon|evening|night))?)\b")
def _r_named_day(m, now):
    w = m.group(1).lower()
    if w == "yesterday" and _LIKE_YESTERDAY.search(m.string, max(0, m.start() - 64), m.start()):
        return None  # "feels like just yesterday": an idiom, not a date
    k = -1 if w in ("yesterday", "last night") else 1 if w.startswith("tomorrow") else 0
    d = now + timedelta(days=k)
    return (*_days(d), _fmt_day(d), True)


@_rule(rf"\b{_NUM_RE}\s+{_UNIT_RE}\s+(ago|back|before|from\s+now|later)\b", needs="ago")
def _r_ago(m, now):
    n, unit, how = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
    if how in ("before", "later"):
        return None  # anchored to another event, not to the message time
    k = _num(n) * (1 if how.startswith("from") else -1)
    if n in _VAGUE:
        if unit != "day":
            unit_label = {"week": "weeks", "weekend": "weekends", "month": "months", "year": "years"}[unit]
            a, b, _ = _shifted(now, unit, k)
            return a, b, f"{n} {unit_label} before {_fmt_day(now)}" if k < 0 else \
                f"{n} {unit_label} after {_fmt_day(now)}", True
        lo, hi = (now + timedelta(days=k - 1), now - timedelta(days=1)) if k < 0 else \
            (now + timedelta(days=1), now + timedelta(days=k + 1))
        return (_days(lo)[0], _days(hi)[1],
                f"a few days {'before' if k < 0 else 'after'} {_fmt_day(now)}", True)
    try:
        a, b, label = _shifted(now, unit, k)
        if unit == "week":  # the day N weeks away, like "last week" (see _r_last_unit)
            label = f"the {unit} of {_fmt_day(now + timedelta(weeks=k))}"
        elif unit == "year" and -2 <= k < 0:  # "a year ago" in Oct 2023: about October 2022
            label = f"about {_fmt_month(now.year + k, now.month)}"
        return a, b, label, True
    except (ValueError, OverflowError, OSError):
        return None  # "4000 years ago": outside what datetime can represent


@_rule(rf"\bin\s+{_NUM_RE}\s+{_UNIT_RE}(?:'?\s*time)?\b")
def _r_in_n(m, now):
    n, unit = m.group(1).lower(), m.group(2).lower()
    if n in _VAGUE:
        return None
    try:
        a, b, label = _shifted(now, unit, _num(n))
        if unit == "week":
            label = f"the {unit} of {_fmt_day(now + timedelta(weeks=_num(n)))}"
        return a, b, label, True
    except (ValueError, OverflowError, OSError):
        return None


@_rule(r"\b(earlier|later)\s+this\s+(week|month|year)\b")
def _r_earlier_this(m, now):
    when, unit = m.group(1).lower(), m.group(2).lower()
    a, b, label = _shifted(now, unit, 0)
    if when == "earlier":
        b = _days(now)[1]
    else:
        a = _days(now)[0]
    return a, b, f"{when} in {label}" if unit != "week" else f"{when} in the {label}", True


@_rule(r"\b(?:this\s+past|over\s+the|on\s+the)\s+weekend\b")
def _r_past_weekend(m, now):
    # the most recent weekend, the current one if it is the weekend now; the
    # coming one if a plan is told ("we'll go on the weekend")
    if now.weekday() < 5 and not m.group(0).startswith("this") and _tense(m) == "future":
        return (*_weekend(now), True)
    d = now if now.weekday() >= 5 else now - timedelta(days=now.weekday() + 1)
    return (*_weekend(d), True)


@_rule(rf"\b(last|this|next|past|coming)\s+{_UNIT_RE}\b")
def _r_last_unit(m, now):
    which, unit = m.group(1).lower(), m.group(2).lower()
    k = {"last": -1, "past": -1, "this": 0, "next": 1, "coming": 1}[which]
    if unit == "weekend" and which in ("last", "past"):
        d = now - timedelta(days=now.weekday() + 1)  # Sunday just gone
        return (*_weekend(d), True)
    a, b, label = _shifted(now, unit, k)
    if unit != "week":
        return a, b, label, True
    # Weeks are labelled against the day they were mentioned ("the week
    # before 3 July 2023"), not by their Monday: it is how people resolve
    # "last week" when they retell it, and doesn't assume when a week starts.
    # Weekends keep their dates ("weekend of 8-9 July 2023"): in the judged
    # LoCoMo run, "the weekend before ..." led readers to the wrong day.
    return a, b, f"the {unit} {('before', 'of', 'after')[k + 1]} {_fmt_day(now)}", True


def _weekday_ref(which: str, wd: int, m: re.Match, now: datetime):
    diff = wd - now.weekday()
    if which in ("last", "this past", "this last", "past"):
        diff = diff - 7 if diff >= 0 else diff
    elif which in ("next", "this coming", "coming"):
        diff = diff + 7 if diff <= 0 else diff
    else:  # "this/on Friday", or a bare "Friday": the tense of the sentence decides
        tense = _tense(m)
        if tense is None:
            if which == "":
                return None
            # "on Friday" told without a tense is usually a retold event; "this
            # Friday" is the one in the current week
            tense = "past" if which == "on" else ("past" if diff < 0 else "future")
        if diff == 0 and which == "this":
            pass
        elif tense == "past":
            diff = diff - 7 if diff >= 0 else diff
        else:
            diff = diff + 7 if diff <= 0 else diff
    d = now + timedelta(days=diff)
    return (*_days(d), f"{_WEEKDAY_NAMES[wd].title()} {_fmt_day(d)}", True)


@_rule(rf"\b(last|this|next|this\s+past|this\s+coming|on|this\s+last)\s+{_DAY_RE}\b(?!')")
def _r_weekday(m, now):
    which = re.sub(r"\s+", " ", m.group(1).lower())
    return _weekday_ref(which, _WEEKDAYS[m.group(2).lower()], m, now)


@_rule(rf"\b(last|this|next|on)\s+{_DAY_ABBR_RE}\b")
def _r_weekday_abbr(m, now):
    return _weekday_ref(m.group(1).lower(), _DAY_ABBR[m.group(2).lower()], m, now)


@_rule(rf"\b(last|next)\s+{_DAY_ABBR_LN_RE}\b")
def _r_weekday_abbr_ln(m, now):
    return _weekday_ref(m.group(1).lower(), _DAY_ABBR[m.group(2).lower()], m, now)


_DATE_AFTER = re.compile(r",?\s+(?:the\s+)?\d")


@_rule(rf"\b{_DAY_RE}\b(?!s\b|'s\b)")
def _r_bare_weekday(m, now):
    """"I went for a check-up Monday", "See you Friday!": only with a clear tense."""
    before = m.string[max(0, m.start() - 8):m.start()]
    if re.search(r"\b(?:every|on|last|this|next|past|coming|of)\s+$", before):
        return None  # handled by the rules above, or habitual / a date ("Friday, 5 May")
    if _DATE_AFTER.match(m.string, m.end()):
        return None  # "Friday 5 May": an absolute date follows
    return _weekday_ref("", _WEEKDAYS[m.group(1).lower()], m, now)


@_rule(r"\b(?:on|by|since|until|till)\s+the\s+(\d{1,2})(?:st|nd|rd|th)\b"
       r"(?!\s+(?:of|quarter|place|floor|grade|row|round|inning|century|anniversary|birthday|time|street|"
       r"avenue|ave|level|game|year|day|week|month|edition|season|half|pick|seed|stage|try|attempt|chapter|"
       r"book|lap|hole|period|set|match|race|lesson|class|draft|version|generation|gen|degree)s?\b)", needs="digit")
def _r_on_the_nth(m, now):
    """"My album dropped on the 11th": the latest 11th, or the next one for a plan."""
    n = int(m.group(1))
    y, mo = now.year, now.month
    future = _tense(m) == "future" and not m.group(0).startswith("since")
    step = 1 if future else -1
    if (n > now.day) if not future else (n <= now.day):
        y, mo = _add_months(y, mo, step)
    for _ in range(3):  # skip months without that day ("the 31st")
        d = _safe_date(y, mo, n)
        if d is not None:
            return (*_days(d), _fmt_day(d), True)
        y, mo = _add_months(y, mo, step)
    return None


@_rule(rf"\b(?:for|after)\s+(?:about\s+|almost\s+|nearly\s+|around\s+|over\s+|roughly\s+)?"
       rf"(\d+|an|a|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+(week|month|year)s?\b"
       r"(?!\s+(?:in|at|ago|later|before|after|from)\b)")
def _r_for_n(m, now):
    """"I've had them for 3 years now" said in 2023: since about 2020.

    Only in the present perfect ("I've been", "we've had", "for a month now"),
    where the span runs up to the message time. "We were teammates for four
    years" or "for a week in Phuket" say how long, not since when.
    """
    c = _clause(m)
    after = m.string[m.end():m.end() + 6].lower()
    perfect = re.search(r"(?:'ve|\bhave|\bhas|'s been|\bbeen)\b", c)
    if m.group(0).startswith("after"):
        # "left my IT job after 3 years": the job began N units before now
        if not re.search(r"\b(?:left|quit|retired|stopped|ended|moved)\b", c):
            return None
    elif not (perfect or after.lstrip().startswith("now")):
        return None
    k, unit = _num(m.group(1)), m.group(2).lower()
    word = "from" if m.group(0).startswith("after") else "since"
    if unit == "year":
        a, b, label = _year(now.year - k)
    elif unit == "month":
        a, b, label = _month(*_add_months(now.year, now.month, -k))
    else:
        d = now - timedelta(weeks=k)
        a, b, label = *_days(d), _fmt_day(d)
    return a, b, f"{word} about {label}", True


@_rule(rf"\b{_MONTH_RE}\s+(?:of\s+)?(last|this|next)\s+year\b", needs="month")
def _r_month_last_year(m, now):
    """"It all started August last year"."""
    y = now.year + {"last": -1, "this": 0, "next": 1}[m.group(2)]
    return (*_month(y, _m(m.group(1))), True)


@_rule(rf"\b(last|this|next|this\s+past|past)\s+{_SEASON_RE}\b", needs="season")
def _r_season(m, now):
    which, name = re.sub(r"\s+", " ", m.group(1).lower()), m.group(2).lower()
    name = "fall" if name == "autumn" else name
    cur, cy = _season_of(now)
    if which == "this":
        y = cy if name == cur else now.year if name != "winter" else (cy if cur == "winter" else now.year)
    elif which in ("last", "this past", "past"):
        y = now.year
        # step back until the season has started before now and isn't the current one
        while True:
            a, _, _ = _season(name, y)
            if a <= now.timestamp() and not (name == cur and y == cy):
                break
            y -= 1
    else:
        y = now.year
        while True:
            a, _, _ = _season(name, y)
            if a > now.timestamp():
                break
            y += 1
    return (*_season(name, y), True)


@_rule(rf"\b(last|this|next|this\s+past|past)\s+{_MONTH_RE}\b(?!\s+\d)", needs="month")
def _r_last_month_name(m, now):
    which, mm = re.sub(r"\s+", " ", m.group(1).lower()), _m(m.group(2))
    if which in ("last", "this past", "past"):
        y = now.year if mm < now.month else now.year - 1
    elif which == "next":
        y = now.year if mm > now.month else now.year + 1
    else:
        y = now.year
    return (*_month(y, mm), True)


@_rule(rf"\b(?:between|from)\s+{_MONTH_RE}\s+(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:and|to|until|till|-)\s+"
       rf"(?:{_MONTH_RE}\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\b,?(?:\s*((?:19|20)\d\d))?", needs="digit")
def _r_month_range(m, now):
    """"between August 11 and August 15 2023", "from May 3 to 7"."""
    y = int(m.group(5)) if m.group(5) else now.year
    m1 = _m(m.group(1))
    m2 = _m(m.group(3)) if m.group(3) else m1
    a, b = _safe_date(y, m1, int(m.group(2))), _safe_date(y, m2, int(m.group(4)))
    if a is None or b is None or b < a:
        return None
    label = (f"{a.day}-{b.day} {_MONTH_NAMES[m1 - 1].title()} {y}" if m1 == m2
             else f"{_fmt_day(a)} to {_fmt_day(b)}")
    return _days(a)[0], _days(b)[1], label, False


@_rule(rf"\b(?:between|from)\s+(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:and|to|until|till|-)\s+(?:the\s+)?"
       rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_RE}\b,?(?:\s*((?:19|20)\d\d))?", needs="digit")
def _r_day_range(m, now):
    """"between 11 and 15 August 2023"."""
    y = int(m.group(4)) if m.group(4) else now.year
    mm = _m(m.group(3))
    a, b = _safe_date(y, mm, int(m.group(1))), _safe_date(y, mm, int(m.group(2)))
    if a is None or b is None or b < a:
        return None
    return _days(a)[0], _days(b)[1], f"{a.day}-{b.day} {_MONTH_NAMES[mm - 1].title()} {y}", False


@_rule(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_RE}\b,?(?:\s*((?:19|20)\d\d))?", needs="digit")
def _r_d_month(m, now):
    y = int(m.group(3)) if m.group(3) else now.year
    d = _safe_date(y, _m(m.group(2)), int(m.group(1)))
    if d is None:
        return None
    return (*_days(d), _fmt_day(d), False)


@_rule(rf"\b{_MONTH_RE}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!:)(?:,?\s*((?:19|20)\d\d))?", needs="digit")
def _r_month_d(m, now):
    if m.group(1).lower() == "may" and not re.search(r"(?:st|nd|rd|th)|\d{4}", m.group(0)) \
            and not _month_context(m):
        return None  # "may 5 people come": the verb, not the month
    y = int(m.group(3)) if m.group(3) else now.year
    d = _safe_date(y, _m(m.group(1)), int(m.group(2)))
    if d is None:
        return None
    return (*_days(d), _fmt_day(d), False)


@_rule(rf"\b(?:in|during|since|until|by|early|late|mid|end\s+of|beginning\s+of)\s+(?:-\s*)?{_MONTH_RE}\b"
       r"(?!\s+\d{1,2}\b)(?:,?\s+((?:19|20)\d\d))?", needs="month")
def _r_in_month(m, now):
    y = int(m.group(2)) if m.group(2) else now.year
    return (*_month(y, _m(m.group(1))), False)


@_rule(rf"\b{_MONTH_RE}\s+((?:19|20)\d\d)\b", needs="digit")
def _r_month_year(m, now):
    return (*_month(int(m.group(2)), _m(m.group(1))), False)


@_rule(r"\b(?:in|since|during|of|by|until)\s+((?:19|20)\d\d)\b", needs="digit")
def _r_year(m, now):
    return (*_year(int(m.group(1))), False)


_FUTURE = re.compile(r"\b(?:will|won't|'ll|going to|gonna|plan(?:ning)?|planned|hope to|can't wait|"
                     r"looking forward|upcoming|scheduled|next)\b|(?:\bam|'m|\bare|'re|\bis)\s+(?:going|heading|off)\b",
                     re.I)


_PAST = re.compile(r"\b(?:was|were|did|didn't|had|went|got|made|took|saw|met|came|ran|won|lost|bought|"
                   r"found|felt|told|said|gave|left|heard|thought|tried|began|started|finished|spent|"
                   r"brought|caught|taught|drove|flew|wrote|read it|sang|swam|ate|drank|threw|broke|"
                   r"fell|held|kept|sent|sold|built|became|chose|forgot|hit|hosted|joined|visited|"
                   r"ago|yesterday|last)\b")
_ED = re.compile(r"\b([a-z]+)\s+([a-z]{3,}ed)\b")
_NOT_PAST_BEFORE_ED = {"am", "m", "is", "are", "re", "be", "being", "been", "get", "getting", "so", "very",
                       "really", "super", "pretty", "feel", "feeling", "too", "more", "most", "all",
                       "s", "need", "needs", "fully", "totally", "will", "ll"}


# How far a clause reaches either side of a match. Unpunctuated text (a
# pasted transcript) otherwise makes every clause the whole text, and every
# date in it costs the length of the text: 72 KB took 49 s to store.
CLAUSE_CHARS = 200


def _clause(m: re.Match) -> str:
    """The sentence around a match, lower-cased, at most ``CLAUSE_CHARS`` each side."""
    s = m.string
    lo = max(0, m.start() - CLAUSE_CHARS)
    hi = min(len(s), m.end() + CLAUSE_CHARS)
    a = max(s.rfind(p, lo, m.start()) for p in ".!?;\n")
    a = lo if a == -1 else a + 1
    b = hi
    for p in ".!?;\n":
        j = s.find(p, m.end(), hi)
        if j != -1:
            b = min(b, j)
    return s[a:b].lower()


def _tense(m: re.Match) -> Optional[str]:
    """"future", "past" or None (no clear sign) for the sentence around ``m``.

    Future signs win: "I went shopping and I'll wear it on Friday". Present
    tense with a time ("my exam is on Friday", "I have a game on Monday")
    reads as a plan, so it counts as future too.
    """
    c = _clause(m)
    if _FUTURE.search(c):
        return "future"
    if _PAST.search(c):
        return "past"
    for w, v in _ED.findall(c):
        if w not in _NOT_PAST_BEFORE_ED and v not in ("need", "excited"):
            return "past"
    if _PLAN.search(c):
        return "future"
    return None


_PLAN = re.compile(r"\b(?:is|are|'s|have|has|got|works?|sounds?|how about|what about|until|till|"
                   r"see you|excited|ready)\b")


def _month_context(m: re.Match) -> bool:
    before = m.string[max(0, m.start() - 12): m.start()].lower()
    return bool(re.search(r"\b(?:on|in|by|since|until|from|of)\s*$", before))


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_ANY_MONTH = re.compile(rf"\b{_MONTH_RE}\b")
_ANY_SEASON = re.compile(rf"\b{_SEASON_RE}\b")
_ANY_AGO = re.compile(r"\b(?:ago|back|now)\b")


# -- public API ----------------------------------------------------------------

def find(text: str, ref: float) -> list[TimeRef]:
    """Every time expression in ``text``, resolved against the epoch time ``ref``.

    Overlapping matches keep the longest (``"the day before yesterday"`` wins
    over ``"yesterday"``). Results are in text order.
    """
    if not text:
        return []
    now = datetime.fromtimestamp(ref)
    low = text.translate(_ASCII_LOWER)  # same length, so spans line up with ``text``
    flags = {"": True, "digit": any(c.isdigit() for c in low), "month": bool(_ANY_MONTH.search(low)),
             "season": bool(_ANY_SEASON.search(low)), "ago": bool(_ANY_AGO.search(low))}
    found: list[TimeRef] = []
    for rx, fn, needs in _RULES:
        if not flags[needs]:
            continue
        for m in rx.finditer(low):
            try:
                r = fn(m, now)
            except (ValueError, OverflowError, OSError, KeyError):
                r = None
            if r is None:
                continue
            a, b, label, rel = r
            found.append(TimeRef(m.start(), m.end(), text[m.start():m.end()], a, b, label, rel))
    found.sort(key=lambda t: (t.start, -(t.end - t.start)))
    out: list[TimeRef] = []
    for t in found:
        if out and t.start < out[-1].end:
            continue
        out.append(t)
    return out


@lru_cache(maxsize=8192)
def dated(text: str, ref: float) -> str:
    """``text`` with each relative time expression followed by its date.

    ``"I ran a charity race last Sunday."`` said on 25 May 2023 becomes
    ``"I ran a charity race last Sunday (Sunday 21 May 2023)."``. Absolute
    dates are left alone, and so is the rest of the text.
    """
    refs = [t for t in find(text, ref) if t.relative]
    if not refs:
        return text
    parts, pos = [], 0
    for t in refs:
        parts.append(text[pos:t.end])
        parts.append(f" ({t.label})")
        pos = t.end
    parts.append(text[pos:])
    return "".join(parts)


_WHEN = re.compile(
    r"^\s*(?:when\b|what\s+(?:date|day|month|year|time|week|weekend)\b|which\s+(?:date|day|month|year|week)\b|"
    r"how\s+long\s+ago\b|in\s+what\s+(?:month|year)\b|on\s+what\s+(?:date|day)\b)", re.I)


def asks_when(query: str) -> bool:
    """True if the question asks for a time ("When did ...", "What year ...")."""
    return bool(_WHEN.search(query or ""))
