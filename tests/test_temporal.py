"""Rule-based temporal reasoning: relative dates resolved against the message time."""

from datetime import datetime

import pytest

from nomem import NoMem
from nomem.annotate import parse_times
from nomem.retrieval import RetrievalConfig
from nomem.temporal import asks_when, dated, find

# Thursday 25 May 2023, 1 PM
REF = datetime(2023, 5, 25, 13, 0).timestamp()


@pytest.mark.parametrize("text, expected", [
    ("I went to the support group yesterday.", "yesterday (24 May 2023)"),
    ("last night was fun", "last night (24 May 2023)"),
    ("the day before yesterday", "the day before yesterday (23 May 2023)"),
    ("I ran a charity race last Sunday.", "last Sunday (Sunday 21 May 2023)"),
    ("I went on Friday", "on Friday (Friday 19 May 2023)"),
    ("I'm going to the game on Friday", "on Friday (Friday 26 May 2023)"),
    ("next Tuesday", "next Tuesday (Tuesday 30 May 2023)"),
    ("I got a puppy two weeks ago!", "two weeks ago (the week of 11 May 2023)"),
    ("3 days ago", "3 days ago (22 May 2023)"),
    ("a check-up a few days ago", "a few days ago (a few days before 25 May 2023)"),
    ("Last week I visited home", "Last week (the week before 25 May 2023)"),
    ("last weekend", "last weekend (weekend of 20-21 May 2023)"),
    ("this past weekend I painted", "this past weekend (weekend of 20-21 May 2023)"),
    ("Last August I told you", "Last August (August 2022)"),
    ("last March", "last March (March 2023)"),
    ("next month", "next month (June 2023)"),
    ("last year", "last year (2022)"),
    ("one year ago", "one year ago (about May 2022)"),
    ("last summer", "last summer (summer 2022)"),
    ("last winter", "last winter (winter 2022-23)"),
    ("earlier this month I quit", "earlier this month (earlier in May 2023)"),
    ("see you in two weeks", "in two weeks (the week of 8 June 2023)"),
    ("tomorrow morning", "tomorrow morning (26 May 2023)"),
])
def test_relative_dates_are_labelled(text, expected):
    assert expected in dated(text, REF)


@pytest.mark.parametrize("text", [
    "On 7 May 2023 I went",           # already absolute
    "It was in May 2023.",
    "we met in 2019",
    "two days later it rained",       # anchored to another event, not the message
    "the week after the party",
    "may 5 people come?",             # the verb
    "Early March, for about a week",  # month without a year: tense decides the year
    "Nothing about time here.",
])
def test_absolute_or_unanchored_text_is_left_alone(text):
    assert dated(text, REF) == text


def test_ranges_and_absolute_dates_are_indexed():
    (a, b), = parse_times("Where was John between August 11 and August 15 2023?", REF)
    assert datetime.fromtimestamp(a) == datetime(2023, 8, 11)
    assert datetime.fromtimestamp(b).date() == datetime(2023, 8, 15).date()
    (a, _), = parse_times("It was on 7 May 2023", REF)
    assert datetime.fromtimestamp(a) == datetime(2023, 5, 7)
    # a bare month is still indexed, in the message's year
    (a, _), = parse_times("in March", REF)
    assert datetime.fromtimestamp(a) == datetime(2023, 3, 1)


def test_longest_match_wins():
    refs = find("the day before yesterday", REF)
    assert len(refs) == 1 and refs[0].label == "23 May 2023"


def test_large_offsets_do_not_raise():
    assert parse_times("4000 years ago", REF) == []


def test_asks_when():
    assert asks_when("When did Caroline go to the support group?")
    assert asks_when("What year did Nate get his turtles?")
    assert asks_when("how long ago was the trip")
    assert not asks_when("What did Caroline do yesterday?")
    assert not asks_when("Where did she go when it rained?")


def test_message_dated_content_keeps_content_verbatim():
    mem = NoMem()
    mem.add("user", "I adopted a cat yesterday.", timestamp=REF)
    m = mem.search("adopted cat", 1)[0]
    assert m.content == "I adopted a cat yesterday."
    assert m.dated_content == "I adopted a cat yesterday (24 May 2023)."


def _filled(**kw):
    mem = NoMem(max_tokens=400, **kw)
    mem.add("user", "I adopted a cat yesterday.", timestamp=REF)
    for i in range(40):
        mem.add("user", f"Filler message number {i} about the weather and other things.", timestamp=REF + 60 * (i + 1))
    return mem


def test_build_context_shows_resolved_dates():
    text = _filled().build_context(query="when did I adopt the cat?").text
    assert "yesterday (24 May 2023)" in text


def test_build_context_can_turn_resolution_off():
    text = _filled(resolve_dates=False).build_context(query="when did I adopt the cat?").text
    assert "I adopted a cat yesterday." in text and "(24 May 2023)" not in text


def test_when_boost_lifts_the_dated_turn():
    mem = NoMem(retrieval=RetrievalConfig(when_time_boost=3.0))
    mem.add("user", "I love my cat Milo, the cat is great.", timestamp=REF)
    mem.add("user", "I adopted Milo the cat last Sunday.", timestamp=REF)
    assert mem.search("When did I get Milo the cat?", 1)[0].content.endswith("last Sunday.")
    with pytest.raises(ValueError):
        RetrievalConfig(when_time_boost=0)


def test_time_match_boost_lifts_turns_in_the_named_time():
    oct_ts = datetime(2023, 10, 12, 12).timestamp()
    wordy = "Dave: I picked up a new hobby! Did I pick up a hobby? Yes, a hobby I picked up."
    q = "Which hobby did Dave pick up in October 2023?"

    def top(boost, said_at, text):
        # near=0: in a two-turn chat each turn's neighbour words are the other turn
        weights = {**RetrievalConfig().weights, "near": 0}
        mem = NoMem(retrieval=RetrievalConfig(time_match_boost=boost, weights=weights))
        mem.add("user", wordy, timestamp=REF)
        mem.add("user", text, timestamp=said_at)
        return mem.search(q, 1)[0].content

    # said in October 2023: only the boost lifts it over the wordier turn
    assert top(1.0, oct_ts, "Dave: Photography is my new hobby.") == wordy
    assert "Photography" in top(3.0, oct_ts, "Dave: Photography is my new hobby.")
    # a turn that names the time counts too, wherever it was said
    assert "Kayaking" in top(3.0, REF, "Dave: Kayaking is my new hobby since October 2023.")
    with pytest.raises(ValueError):
        RetrievalConfig(time_match_boost=0)


def test_weeks_are_labelled_against_the_day_they_were_mentioned():
    ts = datetime(2023, 7, 3, 13).timestamp()
    assert dated("this week I applied", ts) == "this week (the week of 3 July 2023) I applied"
    assert dated("next week we go", ts) == "next week (the week after 3 July 2023) we go"
    assert dated("over the weekend I rested", ts) == "over the weekend (weekend of 1-2 July 2023) I rested"


# Wednesday 10 May 2023, 2 PM
WED = datetime(2023, 5, 10, 14, 0).timestamp()


@pytest.mark.parametrize("text, expected", [
    ("I'll see you on Friday.", "on Friday (Friday 12 May 2023)"),
    ("We're going camping on Friday!", "on Friday (Friday 12 May 2023)"),
    ("My exam is on Friday.", "on Friday (Friday 12 May 2023)"),
    ("I went camping on Friday.", "on Friday (Friday 5 May 2023)"),
    ("On Friday, I got great news", "On Friday (Friday 5 May 2023)"),
    ("See you Friday!", "Friday (Friday 12 May 2023)"),
    ("How about Friday at 5?", "Friday (Friday 12 May 2023)"),
    ("I went for a check-up Monday and", "Monday (Monday 8 May 2023)"),
    ("This Monday I was sick", "This Monday (Monday 8 May 2023)"),
    ("I have a recital this Friday.", "this Friday (Friday 12 May 2023)"),
    ("Last Fri I took my kids to a workshop.", "Last Fri (Friday 5 May 2023)"),
    ("I joined a group last Tues. Great", "last Tues (Tuesday 9 May 2023)"),
    ("Wanna see my moves next Fri?", "next Fri (Friday 12 May 2023)"),
    ("We'll go hiking on the weekend", "on the weekend (weekend of 13-14 May 2023)"),
    ("I went hiking on the weekend", "on the weekend (weekend of 6-7 May 2023)"),
    ("My album dropped on the 8th and", "on the 8th (8 May 2023)"),
    ("I met my team on the 15th after my trip", "on the 15th (15 April 2023)"),
    ("The party is on the 20th!", "on the 20th (20 May 2023)"),
    ("I've had them for 3 years now", "for 3 years (since about 2020)"),
    ("I've been playing for about four months now", "for about four months (since about January 2023)"),
    ("I left my IT job after 3 years.", "after 3 years (from about 2020)"),
    ("It started August last year", "August last year (August 2022)"),
])
def test_tense_and_more_relative_forms(text, expected):
    assert expected in dated(text, WED)


@pytest.mark.parametrize("text", [
    "I love Fridays",
    "Friday, 5 May was fun",
    "we sat on the sun deck",
    "we were down 10 in the 4th quarter",
    "We were teammates for four years in high school",
    "I stayed for a week in Phuket",
    "Monday or Tuesday",                 # no tense: left alone
])
def test_tense_rules_leave_these_alone(text):
    assert dated(text, WED) == text
