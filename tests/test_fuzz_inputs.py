"""Fuzzed and pathological input: add(), search() and build_context() must not
crash or hang, and an add() that fails must not leave half a message behind.

Long-input cases run in a child process with a hard time limit, so a hang
fails the test instead of the whole run. The default sizes are small enough
for every CI run; ``-m stress`` (nightly) repeats them at full size.
"""

import json
import subprocess
import sys
import textwrap
import warnings

import pytest

from nomem import NoMem

AUDIT = "https://claude.ai/artifact/DX1z3PMzymWjgBPtir7irM"
T0 = 1_750_000_000

# -- crash-free on any text ----------------------------------------------------

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, strategies as st  # noqa: E402

any_text = st.text(st.characters(exclude_categories=("Cs",)), max_size=2000)
odd_text = st.one_of(
    any_text,
    st.text(st.sampled_from("​‌‍⁠﻿‮́̈ a1.?"), max_size=500),
    st.integers(-10**60, 10**60).map(str),
    st.lists(st.sampled_from(["on", "Monday", "next", "Friday", "3", "weeks", "ago", "2024-03-05",
                              "03/04/2025", "yesterday", "not", "never", "my", "I", "don't"]),
             max_size=80).map(" ".join),
)


@given(st.lists(st.tuples(st.sampled_from(["user", "assistant", "tool"]), odd_text), max_size=12),
       odd_text, st.integers(1, 800))
def test_any_text_can_be_added_searched_and_packed(turns, query, budget):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mem = NoMem(max_tokens=budget)
        for i, (role, text) in enumerate(turns):
            mem.add(role, text, timestamp=T0 + 60 * i)
        mem.search(query, 10)
        ctx = mem.build_context(query=query)
    assert ctx.tokens_used <= budget


@given(st.floats(-2e9, 2.5e11, allow_nan=False), st.sampled_from(
    ["hello", "I met her yesterday", "we fly next Friday", "in 3 weeks", "on 2024-03-05"]))
def test_any_timestamp_in_the_datetime_range_is_accepted(ts, text):
    """From before 1906 to the year 9900: dates in text resolve without error."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mem = NoMem()
        mem.add("user", text, timestamp=ts)
        mem.build_context(query=text)


# -- a failed add() leaves nothing behind ----------------------------------------

BAD_ADDS = {
    "nan-timestamp": dict(content="hello", timestamp=float("nan")),
    "surrogate": dict(content="hi \ud800"),
    "unserialisable-metadata": dict(content="hello", metadata={"tags": {1, 2}}),
    "millisecond-timestamp": pytest.param(
        dict(content="hello", timestamp=1_765_400_000_000),
        marks=pytest.mark.xfail(strict=True, reason=(
            "New bug: a timestamp in milliseconds (e.g. JavaScript Date.now()) makes "
            "temporal.find() raise 'year out of range', after the row and FTS entry are "
            "written; the next add() commits that half-indexed message. The rollback part "
            f"is audit #1 (one transaction per add), {AUDIT}"))),
}


@pytest.mark.parametrize("kw", list(BAD_ADDS.values()), ids=list(BAD_ADDS))
def test_an_add_that_raises_stores_nothing(kw):
    mem = NoMem()
    mem.add("user", "first good message", timestamp=T0)
    try:
        mem.add("user", **kw)
    except Exception:
        pass
    else:
        return  # accepting the input is fine too; then nothing is half-written
    mem.add("user", "second good message", timestamp=T0 + 1)
    rows = mem.store.conn.execute("SELECT content FROM messages ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["first good message", "second good message"]
    fts = mem.store.conn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()[0]
    assert fts == 2


# -- long inputs finish in bounded time ------------------------------------------

QUADRATIC = pytest.mark.xfail(strict=True, reason=(
    "audit #2: temporal rescans the text before or around each date word (quadratic), on "
    f"add() and again on every build_context that retrieves the message; {AUDIT}"))


def _shapes(n: int, large: bool = False) -> dict:
    """Text shapes that have broken memory layers before, each about ``n`` chars."""
    def rep(unit):
        return (unit * (n // len(unit) + 1))[:n]
    shapes = {
        "plain-words": rep("the quick brown fox jumps over the lazy dog "),
        "sentences": rep("I moved to Berlin last year. My sister lives in Paris. "),
        "one-huge-number": "9" * n,
        "spaced-numbers": rep("12345678901234567890 3.14159e300 -0.0000001 "),
        "japanese": rep("東京で会いました。"),
        "hindi": rep("मुझे क्रिकेट खेलना पसंद है। "),
        "zero-width": rep("a\u200b"),
        "combining-marks": "e" + "\u0301" * (n - 1),
        "emoji": rep("🙂👍🏽"),
        "newlines": "\n" * n,
        "dates": rep("2024-03-05 03/04/2025 yesterday next Tuesday in 3 weeks "),
        # The weekday tense check reads the whole unpunctuated "sentence" for
        # each weekday; the "feels like yesterday" idiom check reads the whole
        # text before each "yesterday".
        "weekdays-no-punctuation": pytest.param(rep("on Monday we met and on Friday I left "),
                                                marks=QUADRATIC),
        "yesterday-no-punctuation": rep("I saw it yesterday and "),
    }
    if large:
        shapes["yesterday-no-punctuation"] = pytest.param(shapes["yesterday-no-punctuation"],
                                                          marks=QUADRATIC)
        # 46 s on a fast machine, over 60 s on a CI runner: the same rescan
        # before each "yesterday", so not strict.
        shapes["dates"] = pytest.param(shapes["dates"], marks=pytest.mark.xfail(
            strict=False, reason=QUADRATIC.kwargs["reason"]))
    return shapes


_CHILD = textwrap.dedent("""
    import json, sys, warnings
    warnings.simplefilter("ignore")
    from nomem import NoMem
    text = json.loads(sys.stdin.read())
    mem = NoMem(max_tokens=2000)
    mem.add("user", text)
    mem.add("user", "a short follow-up")
    mem.search(text[:2000], 5)
    ctx = mem.build_context(query=text[:300])
    assert ctx.tokens_used <= 2000
""")


def _bounded(text: str, seconds: float) -> None:
    try:
        proc = subprocess.run([sys.executable, "-c", _CHILD], input=json.dumps(text),
                              capture_output=True, text=True, timeout=seconds)
    except subprocess.TimeoutExpired:
        pytest.fail(f"add/search/build_context on {len(text):,} chars took over {seconds} s")
    assert proc.returncode == 0, proc.stderr[-2000:]


_SMALL = _shapes(32_000)
_LARGE = _shapes(500_000, large=True)


@pytest.mark.parametrize("text", list(_SMALL.values()), ids=list(_SMALL))
def test_a_32kb_message_is_handled_in_seconds(text):
    _bounded(text, 5)


@pytest.mark.stress
@pytest.mark.parametrize("text", list(_LARGE.values()), ids=list(_LARGE))
def test_a_500kb_message_is_handled_in_bounded_time(text):
    _bounded(text, 60)
