"""ConText-style scope cues: negation, hypothetical, hedge, experiencer, episodic."""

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
