"""Property-based tests (Hypothesis) for NoMem's core promises.

Each test states a rule that must hold for *any* input, then lets Hypothesis
look for a counter-example: random conversations, odd Unicode, tiny and large
budgets. See the audit's pain point #22 ("tests miss whole classes of bug").
"""

import unicodedata

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, strategies as st  # noqa: E402

from nomem import NoMem  # noqa: E402

T0 = 1_750_000_000  # fixed clock, so dates in the context don't depend on today

WORDS = ["I", "my", "sister", "lives", "in", "Paris", "moved", "to", "Berlin", "yesterday",
         "don't", "like", "coffee", "anymore", "we", "met", "on", "Friday", "at", "7pm",
         "Tokyo", "東京", "café", "José", "Москва", "मुंबई", "allergic", "peanuts", "$1,200",
         "2024-03-05", "not", "never", "job", "Google", "Stripe", "🙂", "next", "week"]

sentence = st.lists(st.sampled_from(WORDS), min_size=1, max_size=25).map(" ".join)
# Any printable-or-not Unicode, surrogates excluded (they can't be UTF-8 encoded).
any_text = st.text(st.characters(exclude_categories=("Cs",)), max_size=300)
turn_text = st.one_of(sentence, sentence, any_text)
turn = st.tuples(st.sampled_from(["user", "assistant"]), turn_text)
conversation = st.lists(turn, min_size=0, max_size=25)
query = st.one_of(st.none(), sentence, any_text)


def _mem(turns, **kw):
    mem = NoMem(**kw)
    for i, (role, text) in enumerate(turns):
        mem.add(role, text, timestamp=T0 + 3600 * i)
    return mem


def _recount(mem, ctx) -> int:
    return sum(mem.counter.count_message(m["role"], m["content"]) for m in ctx.messages)


@given(conversation, conversation, query, st.integers(1, 1500), st.floats(0, 1),
       st.floats(0, 0.5), st.booleans(), st.sampled_from(["session", "user"]))
def test_context_never_exceeds_the_budget(turns, earlier, q, budget, facts_ratio,
                                          summary_ratio, update_labels, scope):
    store = _mem(earlier, session_id="earlier").store  # another session, for scope="user"
    mem = _mem(turns, db=store, max_tokens=budget, facts_ratio=facts_ratio,
               summary_ratio=summary_ratio, update_labels=update_labels, scope=scope)
    mem.remember("name", "Ada")
    ctx = mem.build_context(query=q)
    assert ctx.tokens_used <= budget
    # The reported total is not just a claim: recounting what was packed agrees.
    assert _recount(mem, ctx) <= budget


@given(conversation, query, st.integers(50, 1500))
def test_the_same_history_gives_the_same_context(turns, q, budget):
    a = _mem(turns, max_tokens=budget).build_context(query=q)
    b = _mem(turns, max_tokens=budget).build_context(query=q)
    assert a.text == b.text
    assert a.tokens_used == b.tokens_used


@given(conversation, query)
def test_search_is_deterministic(turns, q):
    if q is None:
        return
    first = [m.id for m in _mem(turns).search(q, 10)]
    second = [m.id for m in _mem(turns).search(q, 10)]
    assert first == second


@given(conversation)
def test_messages_are_stored_verbatim(turns):
    mem = _mem(turns)
    stored = mem.store.recent_messages(mem.user_id, mem.session_id, limit=len(turns) + 1)
    assert [(m.role, m.content) for m in reversed(stored)] == turns  # newest first


def _fullwidth(s: str) -> str:
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in s)


FORMS = {
    "NFC": lambda s: unicodedata.normalize("NFC", s),
    "NFD": lambda s: unicodedata.normalize("NFD", s),
    "NFKC": lambda s: unicodedata.normalize("NFKC", s),
    "NFKD": lambda s: unicodedata.normalize("NFKD", s),
    "fullwidth": _fullwidth,
    "zero-width": lambda s: "​".join(s),
}


@given(conversation, sentence, st.sampled_from(sorted(FORMS)), st.sampled_from(sorted(FORMS)))
def test_unicode_forms_of_a_query_find_the_same_memories(turns, q, form_a, form_b):
    mem = _mem(turns + [("user", q)])
    ids_a = [m.id for m in mem.search(FORMS[form_a](q), 10)]
    ids_b = [m.id for m in mem.search(FORMS[form_b](q), 10)]
    assert ids_a == ids_b


@given(conversation, sentence, st.sampled_from(sorted(FORMS)))
def test_unicode_forms_of_stored_text_are_found_by_a_plain_query(turns, text, form):
    text += " zqxv"  # a word no other turn has, so near-duplicates don't hide the target
    mem = _mem(turns)
    target = mem.add("user", FORMS[form](text), timestamp=T0 - 1)
    assert target.id in {m.id for m in mem.search(text, 50)}


@given(conversation, st.lists(sentence, min_size=1, max_size=15), st.booleans())
def test_erase_user_leaves_no_trace_in_the_file_or_wal(others, secrets, wal):
    """Whatever a user said, after erase_user() none of it is left in the
    database file, its WAL or its rollback journal; other users keep theirs."""
    import tempfile
    from pathlib import Path

    from nomem.store import SQLiteStore

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "mem.db"
        store = SQLiteStore(str(path))
        if wal:
            store.conn.execute("PRAGMA journal_mode = WAL")
        bob = _mem(others + [("user", "bob keeps tomatoes")], user_id="bob", db=store)
        marks = [f"secretmark{i:04d}x" for i in range(len(secrets))]
        alice = NoMem(user_id="alice", db=store)
        for i, (mark, text) in enumerate(zip(marks, secrets)):
            alice.add("user", f"{text} {mark}", timestamp=T0 + i)
        alice.remember("pin", "secretpin9931")
        alice.build_context(query=secrets[0])
        alice.erase_user()
        data = b"".join(p.read_bytes() for p in Path(d).iterdir())
        left = [m for m in marks + ["secretpin9931"] if m.encode() in data]
        assert not left
        assert bob.search("tomatoes", 1)
        store.close()
