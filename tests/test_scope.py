"""ConText-style scope cues: negation, hypothetical, hedge, experiencer, episodic."""

from datetime import datetime

import pytest

from nomem.scope import scopes, undo_negation


def one(sent):
    got = scopes(sent)
    assert got, sent
    return got[0]


@pytest.mark.parametrize("sent", [
    "I don't work at Google anymore",
    "I'm not vegetarian any more.",
    "I no longer live in Pune.",
    "I stopped taking ibuprofen.",
    "I came off sertraline.",
    "Sarah isn't my manager anymore.",
    "I never eat meat.",
])
def test_negated(sent):
    assert one(sent).negated


@pytest.mark.parametrize("sent", [
    "I'm not only single.",
    "I can't wait to play guitar.",
    "No doubt it was great.",
    "I'm not sure about that.",
    "I don't think so.",
])
def test_pseudo_triggers_are_not_negations(sent):
    assert not one(sent).negated


def test_scope_ends_at_terminator():
    a, b = scopes("I don't work at Google anymore, I joined Stripe.")
    assert a.negated and not b.negated
    a, b = scopes("I'm not a fan of jazz but I love blues.")
    assert a.negated and not b.negated


def test_conditional_sentence_is_hypothetical_throughout():
    assert all(s.hypothetical for s in scopes("If I get the job, I will move to Berlin."))
    assert one("I might not stay vegetarian forever.").hypothetical
    assert not one("I live in Berlin.").hypothetical


def test_hedges():
    assert one("Maybe I'm not allergic to cats.").uncertain
    assert one("I think I'm allergic to cats.").uncertain
    assert all(s.uncertain for s in scopes("I think, I'm vegan now."))
    assert not one("I'm allergic to cats.").uncertain


@pytest.mark.parametrize("sent,other", [
    ("My sister isn't vegetarian.", True),
    ("My son is not allergic to peanuts.", True),
    ("Not all of my friends are vegan.", True),
    ("Rex doesn't like the rain.", True),
    ("She just moved to Berlin.", True),
    ("My wife and I live in Pune.", False),
    ("Sarah isn't my manager anymore.", False),
    ("Coldplay isn't my favourite band anymore.", False),
    ("My favourite band is Coldplay.", False),
    ("The gala was pushed to 9 May.", False),
    ("I'm not vegetarian.", False),
])
def test_experiencer(sent, other):
    assert one(sent).other is other


def test_episodic():
    assert one("I didn't drink coffee this morning.").episodic
    assert not one("I don't drink coffee anymore.").episodic


@pytest.mark.parametrize("clause,plain", [
    ("I don't work at Google anymore", "i work at google ,"),
    ("I'm not vegetarian any more", "i'm vegetarian ,"),
    ("I'm actually not allergic to shellfish", "i'm allergic to shellfish"),
    ("I stopped taking ibuprofen", "i take ibuprofen"),
    ("I stopped being pescatarian", "i am pescatarian"),
    ("I came off sertraline", "i am on sertraline"),
    ("Sarah isn't my manager", "sarah is my manager"),
])
def test_undo_negation(clause, plain):
    assert undo_negation(clause) == plain


# --- slots read with scope cues ------------------------------------------

from nomem import ApproxCounter, NoMem, annotate as A  # noqa: E402


def _slots(text):
    return [(s.attribute, s.value, s.negated, s.uncertain) for s in A.extract_slots(text)]


def test_negated_slots():
    assert _slots("I don't work at Google anymore, I joined Stripe.") == [
        ("employer", "Google", True, False), ("employer", "Stripe", False, False)]
    assert _slots("I'm not vegetarian any more.") == [("diet", "vegetarian", True, False)]
    assert _slots("I stopped taking ibuprofen.") == [("medication", "ibuprofen", True, False)]
    assert _slots("I don't use a wheelchair anymore since the surgery.") == [
        ("accessibility", "wheelchair", True, False)]


@pytest.mark.parametrize("text", [
    "If I get the job, I will move to Berlin.",
    "My sister just moved to Berlin.",
    "My sister isn't vegetarian.",
    "If I didn't live in Pune, I'd live by the sea.",
    "I don't use a wheelchair at home.",        # limited to one setting
    "I'm not married to my job.",
    "I didn't drink coffee this morning.",
    "I think I live in Leeds.",                 # hedged, not a safety slot
    "I joined a gym.",                          # employer needs a name
])
def test_no_fact_from_look_alikes(text):
    assert [s for s in _slots(text) if not s[2]] == [] and all(
        s[1] not in ("Berlin", "vegetarian", "Pune", "wheelchair", "married", "coffee", "Leeds", "gym")
        for s in _slots(text))


def test_hedged_safety_fact_is_kept_but_marked():
    assert _slots("I think I'm allergic to cats.") == [("allergy", "cats", False, True)]


def mem():
    return NoMem(max_tokens=400, counter=ApproxCounter(), core="")


def test_negation_closes_slot_and_opens_new_value():
    m = mem()
    a = m.add_user("I work at Google.")
    b = m.add_user("I don't work at Google anymore, I joined Stripe.")
    cur = {(r["attribute"], r["value"]) for r in m.facts()}
    assert ("employer", "Stripe") in cur and ("employer", "Google") not in cur
    links = [c for c in m.conflicts() if (c["older_id"], c["newer_id"]) == (a.id, b.id)]
    assert links and links[0]["detail"] == "employer: Google -> Stripe"


def test_diet_negation_updates_diet():
    m = mem()
    m.add_user("I'm vegetarian.")
    m.add_user("I'm not vegetarian any more.")
    assert not [r for r in m.facts() if r["attribute"] == "diet"]
    assert m.conflicts()


def test_allergy_negation_is_always_a_visible_conflict():
    m = mem()
    m.add_user("I am allergic to peanuts.")
    m.add_user("I am not allergic to peanuts, the new test was negative.")
    for i in range(30):  # push both out of the recent window, so they come back as memories
        m.add_user(f"Filler message number {i} about the weather.")
    assert [c for c in m.conflicts() if c["attribute"] == "allergy"]
    assert "CONFLICT" in m.build_context(query="am I allergic to peanuts?").text


def test_hedged_allergy_negation_flags_but_keeps_the_allergy():
    m = mem()
    m.add_user("I'm allergic to cats.")
    m.add_user("Maybe I'm not allergic to cats.")
    assert ("allergy", "cats") in {(r["attribute"], r["value"]) for r in m.facts()}
    assert [c for c in m.conflicts() if c["attribute"] == "allergy"]


def test_hedged_negation_on_ordinary_slot_changes_nothing():
    m = mem()
    m.add_user("I live in Leeds.")
    m.add_user("Maybe I don't live in Leeds anymore.")
    assert ("location", "Leeds") in {(r["attribute"], r["value"]) for r in m.facts()}


# --- negation detector for facts with no slot ------------------------------

def _linked(m, a, b):
    return [c for c in m.conflicts() if (c["older_id"], c["newer_id"]) == (a.id, b.id)]


@pytest.mark.parametrize("old,new", [
    ("I have a car.", "I don't have a car anymore."),
    ("My favourite band is Coldplay.", "Coldplay isn't my favourite band anymore."),
    ("I'm a member of the chess club.", "I'm not a member of the chess club anymore."),
])
def test_negation_detector_links(old, new):
    m = mem()
    a, b = m.add_user(old), m.add_user(new)
    assert [c["kind"] for c in _linked(m, a, b)] == ["negation"]


@pytest.mark.parametrize("old,new", [
    ("I have a car.", "I don't have a car charger with me."),      # more than the old fact
    ("I give my dog a walk daily.", "Don't give up!"),             # imperative, no news cue
    ("I talked to Sam.", "I haven't talked to Sam in a while."),   # no news cue
    ("I eat meat.", "I won't eat meat at the wedding anymore."),   # modal
    ("I live with my parents.", "My friend doesn't live with his parents anymore."),
])
def test_negation_detector_ignores_look_alikes(old, new):
    m = mem()
    a, b = m.add_user(old), m.add_user(new)
    assert _linked(m, a, b) == []


# --- update verbs from the held-out misses ---------------------------------

@pytest.mark.parametrize("old,new", [
    ("The hackathon is on 2 May.", "The hackathon was pushed to 16 May."),
    ("I'm a junior developer.", "I got promoted, I'm a senior developer now."),
    ("My phone is a Samsung Galaxy.", "I got an iPhone, the Samsung died."),
    ("I'm single.", "I'm engaged now!"),
])
def test_update_verbs(old, new):
    m = mem()
    t = datetime(2026, 1, 5).timestamp()  # before May, so "16 May" is still ahead
    a = m.add_user(old, timestamp=t)
    for i in range(5):
        m.add_user(f"Filler message number {i} about the weather.", timestamp=t + 60 * (i + 1))
    b = m.add_user(new, timestamp=t + 3600)
    assert _linked(m, a, b)


@pytest.mark.parametrize("old,new", [
    ("I'm a junior developer.", "My mentor got promoted, she's a senior developer now."),
    ("My laptop is a ThinkPad.", "My old phone died, so I'm using a backup."),
    ("My emergency contact is my dad.", "My dad's car broke down."),
])
def test_update_verbs_ignore_look_alikes(old, new):
    m = mem()
    a, b = m.add_user(old), m.add_user(new)
    assert _linked(m, a, b) == []


# --- hypotheticals and hedges in the update and frame detectors -------------

def test_hypothetical_sentence_changes_nothing():
    m = mem()
    a = m.add_user("I live in Pune.")
    b = m.add_user("If I get the job, I will move to Berlin.")
    c = m.add_user("I'd move to Delhi now if the rent were lower.")
    assert _linked(m, a, b) == [] and _linked(m, a, c) == []
    assert ("location", "Pune") in {(r["attribute"], r["value"]) for r in m.facts()}


def test_hedge_lowers_update_confidence():
    def conf(new):
        m = mem()
        a = m.add_user("The team meeting is at 3pm on Tuesdays.")
        b = m.add_user(new)
        got = _linked(m, a, b)
        return got[0]["confidence"] if got else 0.0
    sure = conf("The team meeting moved to 4pm.")
    hedged = conf("I think the team meeting moved to 4pm.")
    assert sure > hedged


@pytest.mark.parametrize("text", ["My - not sure.", "my ... no", "Our 'not' list", "n't", "", "   ", "?!", "My **notes** aren't done"])
def test_scope_never_raises_on_odd_text(text):
    scopes(text)
    A.extract_slots(text)
