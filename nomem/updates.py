"""Optional "latest mention" labels for retrieved memories (rules, no model).

When a person states something and later states it again differently ("I got
pre-approved for $350,000" in August, "$400,000" in November), both turns are
retrieved and the reader has to guess which one is current. With
``NoMem(update_labels=True)``, retrieved memories are shown oldest to newest,
and when two or more of them, said on different days, share the question's
topic words, the newest is marked ``(latest mention of this)`` and the others
``(earlier mention; a later one exists)``.

Off by default. Measured with gpt-4o-mini answering and judging (1,000-token
contexts): LongMemEval knowledge-update questions 75.6 -> 84.6, but questions
that count across sessions 66.2 -> 63.2 and LoCoMo open-domain 46.9 -> 42.7,
because the reader skips "earlier" items it should have counted. Overall
LoCoMo 74.2 -> 73.8 and LongMemEval 76.0 -> 76.8, neither significant. Turn it
on for assistants whose users' facts change (preferences, plans, numbers),
not for ones that mostly answer "how many" or "list all" questions.
"""
from __future__ import annotations

import re
from typing import Iterable

LATEST = " (latest mention of this)"
EARLIER = " (earlier mention; a later one exists)"

_STOP = frozenset("""a an the of to in on and or is was were be been for with at by from it its as that this
these those i my me mine you your he she they we his her their our us do did does have has had what which who
whom when where why how many much any some all can could would should will just about into over than then there
here so not no yes up out""".split())


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 4 and w.endswith("s") else w


def topic_words(text: str) -> set[str]:
    """Lowercased content words (3+ letters, no stopwords, plural ``s`` dropped)."""
    return {_stem(w) for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in _STOP and len(w) > 2}


def mention_labels(messages: Iterable, query: str, *, head_chars: int = 600) -> dict[int, str]:
    """``{message id: label}`` for messages that mention the query's topic on different days.

    A message is on topic when its first ``head_chars`` characters share at
    least 2 of the query's topic words (3 when the query has 5 or more). Labels
    are given only when on-topic messages span two or more calendar days.
    """
    q = topic_words(query or "")
    if len(q) < 2:
        return {}
    need = 2 if len(q) < 5 else 3
    from datetime import datetime

    on_topic = [m for m in messages if len(topic_words(m.content[:head_chars]) & q) >= need]
    if len({datetime.fromtimestamp(m.created_at).date() for m in on_topic}) < 2:
        return {}
    latest = max(m.created_at for m in on_topic)
    return {m.id: LATEST if m.created_at == latest else EARLIER for m in on_topic}
