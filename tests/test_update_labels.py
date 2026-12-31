"""Opt-in 'latest mention' labels: off by default, oldest-to-newest order, budget kept."""
from datetime import datetime

from nomem import ApproxCounter, NoMem
from nomem.updates import EARLIER, LATEST, mention_labels


def _ts(m, d):
    return datetime(2023, m, d, 10).timestamp()


def _mem(**kw):
    kw.setdefault("guard_memories", False)  # this file tests label order, not the guard
    mem = NoMem(max_tokens=400, counter=ApproxCounter(), **kw)
    mem.add_user("I usually go to the gym at 7:00 pm on weekdays.", timestamp=_ts(5, 1))
    for i in range(12):
        mem.add_user(f"filler chatter {i} about cooking pasta", timestamp=_ts(5, 2 + i))
    mem.add_user("These days I usually go to the gym at 6:00 pm, it fits better.", timestamp=_ts(6, 1))
    for i in range(60):
        mem.add_user(f"more filler {i} about films", timestamp=_ts(6, 2) + i * 3600)
    return mem


Q = "What time do I usually go to the gym?"


def test_off_by_default():
    text = _mem().build_context(query=Q).text
    assert "7:00 pm" in text and "6:00 pm" in text
    assert LATEST not in text and EARLIER not in text


def test_labels_newest_and_orders_oldest_first():
    mem = _mem(update_labels=True)
    res = mem.build_context(query=Q)
    text = res.text[res.text.index("Relevant earlier context:"):]
    old, new = text.index("7:00 pm"), text.index("6:00 pm")
    assert old < new
    assert LATEST in text[new:].split("\n")[0]
    assert EARLIER in text[old:new]
    assert res.tokens_used <= 400


def test_no_labels_when_same_day_or_off_topic():
    class M:
        def __init__(self, i, c, t):
            self.id, self.content, self.created_at = i, c, t
    same_day = [M(1, "gym at 7 pm", _ts(5, 1)), M(2, "gym at 6 pm", _ts(5, 1) + 60)]
    assert mention_labels(same_day, "what time do I go to the gym usually") == {}
    off = [M(1, "pasta recipe", _ts(5, 1)), M(2, "film night", _ts(6, 1))]
    assert mention_labels(off, "what time do I go to the gym usually") == {}
    assert mention_labels(same_day, "gym") == {}  # one topic word is too little
