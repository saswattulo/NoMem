"""Long messages must cost time in proportion to their length, not its square."""

import time
from datetime import datetime

from nomem import NoMem, temporal
from nomem.annotate import ANNOTATE_CHARS, annotate
from nomem.tokens import ApproxCounter

REF = datetime(2023, 5, 25, 12).timestamp()


def _repeat(unit: str, kb: int) -> str:
    return (unit * (kb * 1024 // len(unit) + 1))[: kb * 1024]


def test_unpunctuated_weekdays_are_linear():
    # One endless sentence: every weekday used to rescan the whole text.
    text = _repeat("on Monday we met and on Friday I left and I saw it yesterday and ", 256)
    t = time.perf_counter()
    refs = temporal.find(text, REF)
    assert time.perf_counter() - t < 5  # was minutes
    assert len(refs) > 1000


def test_long_message_add_and_build_context_stay_fast():
    text = _repeat("on Monday we met and on Friday I left and I saw it yesterday and ", 128)
    mem = NoMem(1000, counter=ApproxCounter())
    t = time.perf_counter()
    mem.add_user(text, timestamp=REF)
    temporal.dated.cache_clear()  # the read path dates the text again
    mem.build_context("when did we meet on Monday?")
    assert time.perf_counter() - t < 10  # 72 KB alone took ~49 s to add and ~22 s to read


def test_idiom_check_still_works():
    assert temporal.find("It feels like just yesterday we met.", REF) == []
    assert temporal.find("I saw her yesterday.", REF)[0].label == "24 May 2023"


def test_clause_is_bounded_but_sentences_unchanged():
    # A short sentence reads the same as before: past tense, so last Friday.
    refs = temporal.find("We went hiking on Friday.", REF)
    assert refs and refs[0].label.startswith("Friday 19 May")
    refs = temporal.find("I will go hiking on Friday.", REF)
    assert refs and refs[0].label.startswith("Friday 26 May")


def test_annotation_reads_only_the_head_of_huge_text():
    tail = " I moved to Berlin."
    text = "x " * ANNOTATE_CHARS + tail
    ann = annotate(text, REF)
    assert not any("berlin" in str(s).lower() for s in ann.slots)
    assert ann.norm_hash  # hash still covers the whole text
