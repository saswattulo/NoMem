from datetime import datetime

import pytest

from nomem import ApproxCounter, NoMem
from nomem import annotate as A
from nomem.store import SQLiteStore

REF = datetime(2023, 5, 8, 13, 56).timestamp()


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def mk(**kw) -> NoMem:
    return NoMem(max_tokens=kw.pop("max_tokens", 2000), counter=ApproxCounter(), **kw)


def fts() -> bool:
    return SQLiteStore(":memory:").fts_enabled


# -- annotate -----------------------------------------------------------------

def test_relative_and_absolute_dates_resolve_against_message_time():
    days = lambda text: [(_day(a), _day(b)) for a, b in A.parse_times(text, REF)]
    assert days("I went there yesterday") == [("2023-05-07", "2023-05-07")]
    assert days("We met 2 weeks ago") == [("2023-04-24", "2023-04-30")]
    assert days("It was on 25 April 2023") == [("2023-04-25", "2023-04-25")]
    assert days("see you May 20th") == [("2023-05-20", "2023-05-20")]
    assert days("back in March") == [("2023-03-01", "2023-03-31")]
    assert days("last Friday was fun") == [("2023-05-05", "2023-05-05")]
    assert days("no dates here") == []


def test_out_of_range_relative_dates_are_skipped_not_raised():
    # Found by LongMemEval: a history chat about antiquity crashed add().
    assert A.parse_times("Rome was founded 4000 years ago", REF) == []
    assert A.parse_times("99999999999 days ago", REF) == []
    mk().add("user", "The pyramids were built about 4500 years ago.")


def test_slots_are_conservative_first_person_facts():
    s = {(x.attribute, x.value, x.negated) for x in A.extract_slots(
        "My name is Saswat and I live in Bangalore. I'm severely allergic to peanuts.")}
    assert s == {("name", "Saswat", False), ("location", "Bangalore", False),
                 ("allergy", "peanuts", False)}
    assert A.extract_slots("Do you live in Paris?") == []           # questions are not facts
    # A negation never asserts a fact: it can only close one.
    assert [(x.attribute, x.value, x.negated) for x in A.extract_slots("I am not allergic to cats.")] == [
        ("allergy", "cats", True)]
    neg = A.extract_slots("I don't like coffee anymore.")
    assert [(x.attribute, x.value, x.negated) for x in neg] == [("likes", "coffee", True)]
    moved = A.extract_slots("I moved to Berlin last month.")
    assert [(x.attribute, x.value) for x in moved] == [("location", "Berlin")]
    resumed = A.extract_slots("I started eating chicken again last month.")
    assert [(x.attribute, x.value) for x in resumed] == [("diet", "chicken")]


def test_entities_skip_sentence_fillers_and_speaker_prefix():
    assert set(A.entities("Caroline: Hey Mel! I went to the LGBTQ center in San Francisco")) == {
        "mel", "san francisco", "lgbtq"}


def test_entities_strip_possessive_so_questions_match_statements():
    assert A.entities("What is Caroline's identity?") == ["caroline"]
    assert A.entities("What does Melanie's family give her?") == ["melanie"]
    assert set(A.entities("Melanie: Caroline went to San Francisco")) == {"caroline", "san francisco"}
    # a genuine apostrophe-in-name isn't mistaken for a possessive
    assert A.entities("O'Brien went to the store") == ["o'brien"]


def test_importance_ranks_facts_above_filler():
    assert A.importance("Thanks!") == 0.0
    assert A.importance("I'm allergic to peanuts, remember that.", A.extract_slots(
        "I'm allergic to peanuts")) > A.importance("The weather is ok today.")


def test_near_duplicate_hash():
    a = A.simhash("I really love hiking in the mountains on weekends")
    b = A.simhash("I really love hiking in the mountains on the weekends")
    c = A.simhash("The quarterly report is due next Tuesday")
    assert A.hamming(a, b) < A.hamming(a, c)


# -- write path ---------------------------------------------------------------

def test_timestamp_backdates_a_message():
    mem = mk()
    m = mem.add_user("hello", timestamp=REF)
    assert m.created_at == REF
    assert mem.store.recent_messages("default", "default")[0].created_at == REF


def test_new_single_value_supersedes_old_one_and_keeps_history():
    mem = mk()
    mem.add_user("I live in Paris.", timestamp=REF)
    mem.add_user("I moved to Berlin.", timestamp=REF + 86400)
    current = {(f["attribute"], f["value"]) for f in mem.facts()}
    assert current == {("location", "Berlin")}
    hist = mem.fact_history()
    paris = next(f for f in hist if f["value"] == "Paris")
    assert paris["valid_to"] == REF + 86400 and paris["closed_by"] is not None


def test_out_of_order_timestamp_does_not_corrupt_valid_interval():
    # A fact can arrive after a chronologically newer one (backfilled
    # import, corrected timestamp). The newer fact must stay the current
    # one, and every interval must still satisfy valid_to >= valid_from.
    mem = mk()
    mem.add_user("I live in Bangalore.", timestamp=REF + 86400)
    mem.add_user("I live in Pune.", timestamp=REF)
    current = {(f["attribute"], f["value"]) for f in mem.facts()}
    assert current == {("location", "Bangalore")}
    hist = mem.fact_history()
    for f in hist:
        if f["valid_to"] is not None:
            assert f["valid_to"] >= f["valid_from"]
    pune = next(f for f in hist if f["value"] == "Pune")
    assert pune["valid_from"] == REF
    assert pune["valid_to"] == REF + 86400


def test_multi_value_slots_accumulate_and_negation_closes_one():
    mem = mk()
    mem.add_user("I love coffee.")
    mem.add_user("I love tea.")
    mem.add_user("I don't like coffee anymore.")
    assert {f["value"] for f in mem.facts() if f["attribute"] == "likes"} == {"tea"}


def test_stating_the_opposite_closes_the_earlier_slot():
    # "likes"/"dislikes" are opposites (NoMem._apply_slots' `opposite` map):
    # saying you hate something you'd said you loved must close the old
    # "likes" slot, not just add a competing "dislikes" one and leave both
    # open as if they were unrelated multi-value facts.
    mem = mk()
    mem.add_user("I love coffee.", timestamp=REF)
    mem.add_user("I hate coffee.", timestamp=REF + 86400)
    current = {(f["attribute"], f["value"]) for f in mem.facts()}
    assert current == {("dislikes", "coffee")}
    hist = mem.fact_history()
    liked = next(f for f in hist if f["attribute"] == "likes" and f["value"] == "coffee")
    assert liked["valid_to"] == REF + 86400 and liked["closed_by"] is not None


def test_assistant_turns_do_not_write_user_facts():
    mem = mk()
    mem.add_assistant("I love helping with travel plans.")
    assert mem.facts() == []


def test_annotation_can_be_turned_off():
    mem = mk(annotate=False)
    mem.add_user("I live in Paris.")
    assert mem.facts() == []
    assert mem.store.annotations([1]) == {}


def test_annotate_off_with_conflicts_on_warns_instead_of_silently_doing_nothing():
    # conflicts' default is enabled=True; with annotate=False neither slot
    # facts nor contradiction detection can run (both live in the
    # annotation step), so this combination must say so, not go quiet.
    with pytest.warns(UserWarning, match="conflicts is enabled but annotate=False"):
        mk(annotate=False)
    # Explicitly disabling conflicts alongside annotate=False is fine, no warning.
    import warnings as _w
    from nomem.conflicts import ConflictConfig
    with _w.catch_warnings():
        _w.simplefilter("error")
        mk(annotate=False, conflicts=ConflictConfig(enabled=False))


# -- retrieval ----------------------------------------------------------------

def test_search_reports_which_rankers_found_each_hit():
    if not fts():
        pytest.skip("FTS5 not available")
    mem = mk()
    mem.add_user("My dentist appointment got moved.")
    mem.add_user("unrelated chatter about the weather")
    hits = mem.search_hits("when is the dentist appointment?", 3)
    assert hits[0].message.content.startswith("My dentist")
    assert any(r.startswith("keyword#") for r in hits[0].reasons)


def test_search_collapses_exact_duplicates():
    if not fts():
        pytest.skip("FTS5 not available")
    mem = mk()
    for _ in range(4):
        mem.add_user("the launch code is purple banana")
    mem.add_user("purple is a colour")
    hits = mem.search_hits("purple banana launch code", 5)
    contents = [h.message.content for h in hits]
    assert contents.count("the launch code is purple banana") == 1
    assert any(r.startswith("repeats") for r in hits[0].reasons)


def test_time_ranker_finds_messages_about_a_date():
    if not fts():
        pytest.skip("FTS5 not available")
    mem = mk(retrieval_top_k=3)
    mem.add_user("We had the team offsite.", timestamp=REF)
    for i in range(20):
        mem.add_user(f"filler message {i}", timestamp=REF + 86400 * (i + 3))
    hits = mem.search_hits("what happened on 8 May 2023 offsite", 3)
    assert hits[0].message.content == "We had the team offsite."
    assert any(r.startswith("time#") for r in hits[0].reasons)


def test_retrieved_memories_carry_their_date():
    if not fts():
        pytest.skip("FTS5 not available")
    mem = mk(max_tokens=120)
    mem.add_user("I adopted a puppy named Rex.", timestamp=REF)
    for i in range(30):
        mem.add_user(f"unrelated filler number {i}")
    res = mem.build_context(query="what is my puppy called?")
    assert "[8 May 2023] user: I adopted a puppy named Rex." in res.text


# -- state card and superseded facts -----------------------------------------

def test_state_card_answers_a_question_with_no_shared_keyword():
    mem = mk(max_tokens=300)
    mem.add_user("I work as a nurse at St Mary's hospital.", timestamp=REF)
    for i in range(40):
        mem.add_user(f"unrelated filler number {i}")
    res = mem.build_context(query="what is my job?")
    assert "Known facts:" in res.text and "job: nurse" in res.text
    assert any(e.action == "facts" for e in res.log)
    assert res.tokens_used <= 300


def test_state_card_without_query_is_a_profile_and_respects_its_cap():
    mem = mk(max_tokens=200, facts_ratio=0.2)
    mem.remember("preferred name", "Sas")
    for city in ["Paris", "Rome", "Oslo"]:
        mem.add_user(f"I live in {city}.")
    res = mem.build_context()
    card = next(m["content"] for m in res.messages if m["content"].startswith("Known facts:"))
    assert "preferred name: Sas" in card and "location: Oslo" in card
    assert "Paris" not in card  # superseded values are history, not current facts
    assert mem.counter.count_message("system", card) <= int(200 * 0.2)


def test_facts_ratio_zero_disables_the_card():
    mem = mk(facts_ratio=0)
    mem.add_user("I live in Paris.")
    assert "Known facts" not in mem.build_context().text


def test_retrieved_superseded_fact_is_flagged_with_the_new_value():
    if not fts():
        pytest.skip("FTS5 not available")
    mem = mk(max_tokens=260, facts_ratio=0)
    mem.add_user("I live in Paris near the canal.", timestamp=REF)
    for i in range(30):
        mem.add_user(f"unrelated filler number {i}", timestamp=REF + 60 * i)
    mem.add_user("I moved to Berlin.", timestamp=REF + 86400 * 30)
    for i in range(30):
        mem.add_user(f"more unrelated filler {i}", timestamp=REF + 86400 * 31 + i)
    res = mem.build_context(query="the canal in Paris")
    assert ('I live in Paris near the canal. [CONFLICT: changed on 7 June 2023 '
            '(location: Paris near the canal -> Berlin); user said "I moved to Berlin."]') in res.text


def test_invalid_facts_ratio_raises():
    with pytest.raises(ValueError):
        mk(facts_ratio=1.5)


# -- extractive compaction ----------------------------------------------------

def test_extractive_compactor_quotes_key_sentences_within_budget():
    from nomem.compactor import ExtractiveCompactor
    from nomem.models import Message

    msgs = [
        Message("user", "Hi there! I'm planning a trip to Tokyo in March. My budget is 2000 dollars.", id=1, created_at=REF),
        Message("assistant", "Nice!", id=2, created_at=REF),
        Message("user", "I'm allergic to peanuts, remember that. The weather is ok.", id=3, created_at=REF),
    ]
    counter = ApproxCounter()
    out = ExtractiveCompactor().compact(msgs, max_tokens=40, counter=counter)
    assert counter.count_message("system", out) <= 40
    lines = out.splitlines()[1:]
    assert lines and all(l.startswith("- [8 May 2023] ") for l in lines)
    for line in lines:  # every line is a verbatim sentence from a message
        sent = line.split(": ", 1)[1]
        assert any(sent in m.content for m in msgs)
    assert "Nice!" not in out


def test_summary_slice_quotes_dropped_turns_and_holds_the_budget():
    mem = mk(max_tokens=200, summary_ratio=0.3, facts_ratio=0)
    mem.add_user("My sister's wedding is on 12 August in Lisbon, remember that.", timestamp=REF)
    for i in range(40):
        mem.add_user(f"ok {i}")
    res = mem.build_context()
    assert "Earlier conversation (key sentences):" in res.text
    assert "wedding is on 12 August in Lisbon" in res.text
    assert any(e.action == "summarized" for e in res.log)
    assert res.tokens_used <= 200


def test_summary_is_off_by_default():
    mem = mk(max_tokens=100)
    mem.add_user("My sister's wedding is on 12 August in Lisbon, remember that.")
    for i in range(40):
        mem.add_user(f"ok {i}")
    assert "Earlier conversation" not in mem.build_context().text


# -- optional vectors ---------------------------------------------------------

def test_vector_ranker_finds_a_spelling_variant_keywords_miss(tmp_path):
    from nomem import HashingEmbedder

    db = str(tmp_path / "v.db")
    emb = HashingEmbedder()
    mem = mk(db=db, embedder=emb, retrieval_top_k=3)
    mem.add_user("We visited the Guggenheim museum.")
    for i in range(20):
        mem.add_user(f"filler line number {i}")
    hits = mem.search_hits("guggenhiem", 3)  # typo: no keyword match
    assert hits and hits[0].message.content.startswith("We visited the Guggenheim")
    assert any(r.startswith("vector#") for r in hits[0].reasons)
    mem.close()

    # Vectors persist: a fresh instance (and embedder) searches them.
    again = mk(db=db, embedder=HashingEmbedder(), retrieval_top_k=3)
    assert again.search("guggenhiem", 1)[0].content.startswith("We visited")
    # ...and new writes join the cached matrix.
    again.add_user("The Rijksmuseum was crowded.")
    assert again.search("rijksmusem", 1)[0].content.startswith("The Rijksmuseum")


def test_embedder_is_optional_and_off_by_default():
    mem = mk()
    assert mem.embedder is None
    mem.add_user("hello")
    assert mem.store.vectors("default", "default") == []
