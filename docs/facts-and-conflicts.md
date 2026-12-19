# Facts and contradictions

## Slot facts

When a user says something about themselves, NoMem records it as a *slot
fact*: a subject, an attribute and a value, with the time it became true and
the message that said it.

| Attribute | Example statement | Kind |
| --- | --- | --- |
| `name` | "My name is Saswat." | single value |
| `age` | "I'm 29 years old." | single value |
| `location` | "I live in Pune." / "I moved to Bangalore." | single value |
| `job` | "I work as a backend engineer." | single value |
| `employer` | "I work at Acme." | single value |
| `diet` | "I'm vegetarian." / "I started eating chicken again." | single value |
| `my <thing>` | "My favourite band is Radiohead." / "My dog is called Max." | single value |
| `employer` | "I joined Stripe." (a name only) | single value |
| `relationship` | "I'm single." / "We got married." | single value |
| `allergy` | "I'm allergic to peanuts." | many values |
| `intolerance` | "I'm lactose intolerant." | many values |
| `medication` | "I'm on metformin." / "I take insulin twice a day." | many values |
| `accessibility` | "I use a wheelchair." / "I'm hard of hearing." | many values |
| `likes` / `dislikes` | "I love hiking." / "I can't stand olives." | many values |

The patterns are deliberately conservative: questions are skipped and
assistant turns never write facts about the user unless a speaker is named.
Precision matters more than recall here, because a wrong fact on the card is
worse than a missing one; the message itself is still stored and searchable
either way.

### Negation, hypotheticals, hedges and other people

Each clause is read with ConText-style scope cues (`nomem.scope`, rules only,
after the NegEx/ConText systems from clinical NLP). A negation ("not", "no
longer", "never", "don't ... anymore", "stopped taking") covers its clause up
to "but", "however" or a comma; "not only", "no doubt" and "can't wait" are
not negations.

| The clause is ... | Example | What happens |
| --- | --- | --- |
| negated | "I don't work at Google anymore, I joined Stripe." | closes `employer: Google`, opens `employer: Stripe`, links a conflict |
| negated, but narrower than the fact | "I don't use a wheelchair at home." | nothing: only a cue like "anymore" may follow the value |
| hypothetical | "If I get the job, I will move to Berlin." | no fact, no conflict |
| about someone else | "My sister isn't vegetarian." | no fact, no conflict |
| one occasion | "I didn't drink coffee this morning." | no fact, no conflict |
| hedged | "I think I live in Leeds." / "Maybe I'm not allergic to cats." | no change, except on safety slots (below); update links lose confidence |

**Safety slots** (`allergy`, `intolerance`, `medication`, `diet`,
`accessibility`) are stricter: closing one always links a visible conflict,
never a silent update; a hedged mention is still recorded; and a hedged
negation links a conflict but keeps the fact, so the agent sees both.

```python
mem.add_user("I live in Pune.")
mem.add_user("I moved to Bangalore last week!")

mem.facts()          # current: location = Bangalore
mem.fact_history()   # every fact, including Pune with valid_to set
mem.facts("user")    # filter by subject
```

A new value for a single-valued attribute closes the old row (`valid_to` and
`closed_by` are set) instead of deleting it, so you can always ask what used
to be true. A negation closes the matching fact: "I don't like X" closes
`likes = X`, "I'm not vegetarian any more" closes `diet = vegetarian`.

### Pinned facts

For facts the patterns can't know, pin them yourself:

```python
mem.remember("preferred name", "Sas")
mem.remember("timezone", "Asia/Kolkata")
```

Pinned facts join the Known-facts card in every context for that user.

### The Known-facts card

`build_context()` puts a short card after the core persona, query-relevant
facts first, using at most `facts_ratio` of the budget:

```text
Known facts:
- location: Bangalore (since 20 March 2026; before that Pune, said 1 March 2026)
- job: backend engineer (since 2 February 2026)
- preferred name: Sas
```

The card finds facts by meaning, not just by shared words: "what do I do for
a living?" matches `job` with no keyword in common.

## Contradictions

People change their minds, addresses and flight times. NoMem doesn't pick a
winner or rewrite anything. When a newer memory changes an older one, both
are kept, linked as a *conflict*, and shown together with their dates, so the
agent's own model decides what is true now.

Four deterministic detectors run on every write:

| Detector | Catches | Example |
| --- | --- | --- |
| `slot` | A single-valued fact gets a new value, or a like is negated | "I live in Pune" ... "I moved to Bangalore" |
| `frame` | The same sentence with a different number, time, date or name | "I have 2 kids" ... "I have 3 kids" |
| `update` | An update cue ("moved", "postponed", "now", "actually", "instead", "transferred", "went up" ...) plus a shared topic word and a changed value of the same type, from the same speaker | "My flight leaves at 9am" ... "Actually my flight got moved to 11am" |
| `update` (ending) | The speaker quits, stops, sells or trades in something an earlier present-tense statement of theirs named, or the thing itself died or broke | "I'm on the keto diet" ... "I stopped keto"; "My phone is a Samsung" ... "the Samsung died" |
| `negation` | A negated statement about the speaker with a news cue ("anymore", "no longer", "actually") whose topic words all appear in an earlier present-tense statement | "I have a car" ... "I don't have a car anymore" |

Values are numbers (also in words: "two cars" is the same value as "2
cars"), ordinals ("the 7th floor"), times, weekdays, upcoming dates and
names, including lower-camel-case and handle-like names ("iPhone",
"nightowl42"). With a "now", "instead" or "these days", a one-word swap in an
otherwise identical short statement counts too ("my go-to drink is tea" ...
"my go-to drink is coffee these days").

Two guards keep look-alikes apart: a statement that adds rather than
replaces ("I'm *also* reading X now") is never an update, and a shared word
with a different modifier on each side ("*piano* practice" / "*swimming*
practice") names two different things.

Recency only decides direction: the later memory is marked as the update.
A retrieved memory then reads:

```text
- [5 January 2026] user: My flight leaves at 9am on Friday. [CONFLICT: changed on 25 January 2026 (flight: 09:00 -> 11:00); user said "Actually my flight got moved to 11am."]
```

`mem.conflicts()` lists every pair:

```python
[{
  "older_id": 1, "newer_id": 3,
  "older": "My flight leaves at 9am on Friday.",
  "newer": "Actually my flight got moved to 11am.",
  "older_at": 1767571200.0, "newer_at": 1769299200.0,
  "kind": "update", "detail": "flight: 09:00 -> 11:00",
  "confidence": 0.6, "attribute": None, ...
}]
```

With an embedder, vector neighbours add candidates and raise confidence.

### How accurate is it?

The rules aim for precision:

- On real LoCoMo chat they flag 3 pairs in 5,882 turns.
- On a fresh held-out set of 30 updates and 30 look-alike controls, written
  and committed before the latest rule changes and measured once at the end,
  they catch **21 of 30 with 0 false flags** (14 of 30 before the changes).
- The previous held-out set (25 + 25) went from 20 of 25 to 25 of 25, but
  its misses guided the changes, so that is not an independent number. The
  same goes for the 30-case set above after the negation round: its misses
  ("pushed to", "got promoted", "I'm engaged now") were fixed, taking it to
  25 of 30.
- On a sealed negation set of 20 negated updates and 20 look-alikes
  (someone else, a hypothetical, one occasion, a different thing, "not
  only"), written before the negation rules and measured once at the end,
  they catch **19 of 20 with 0 false flags** (2 of 20 before). On the 8
  safety-slot pairs: 7 caught, 0 false flags.

Still missed: a change of person ("my dad" -> "my wife"), changes that share
no topic word ("I bank with Barclays" ... "I moved my account to Monzo"),
"in the morning" -> "in the evening", and a negation followed by a time
phrase with no news cue ("I came off sertraline last month").

### Tuning

```python
from nomem import NoMem, ConflictConfig

mem = NoMem(conflicts=ConflictConfig(
    min_confidence=0.6,      # weakest link that is stored
    show_min_confidence=0.6, # weakest link shown as a marker
    show_per_memory=2,       # markers per memory (0 hides them)
    update=True,             # the update-cue detector
    frame=True,              # the frame detector
    negation=True,           # the negation detector
))

NoMem(conflicts=ConflictConfig(enabled=False))  # turn it off
```

All fields are listed in [Configuration](configuration.md#conflictconfig).

## Latest-mention labels

Conflict detection catches changes it has a rule for, such as a slot value
("gym time: 7 pm -> 6 pm"). Many updates don't fit a rule: "I got
pre-approved for $350,000" in August and "remember when I got pre-approved
for $400,000?" in November. Both turns are retrieved, and the reader has to
guess which is current. Often it picks the first one it reads.

`NoMem(update_labels=True)` shows retrieved memories oldest to newest. When
two or more of them, said on different days, share the question's topic
words, the newest is marked `(latest mention of this)` and the others
`(earlier mention; a later one exists)`:

```text
- [11 August 2023] user: ... I got pre-approved for $350,000 from Wells Fargo. (earlier mention; a later one exists)
- [30 November 2023] user: ... remember when I got pre-approved for $400,000 from Wells Fargo? (latest mention of this)
```

The rule is plain word overlap with the question, no model.
`nomem.updates.mention_labels(messages, query)` gives the same labels for
your own search results.

It is off by default, because it helps one kind of question and hurts
another. Measured with gpt-4o-mini answering and judging, 1,000-token
contexts, packed search (December 2026):

| | Off | On |
| --- | --- | --- |
| LongMemEval knowledge-update (78 q) | 75.6 | **84.6** |
| LongMemEval multi-session counting (133 q) | **66.2** | 63.2 |
| LongMemEval, all 500 | 76.0 | 76.8 (95% CI of the change -1.8 to +3.6) |
| LoCoMo open-domain (96 q) | **46.9** | 42.7 |
| LoCoMo, all 1,540 | 74.2 | 73.8 (95% CI -1.8 to +1.0) |

Turn it on for an assistant whose users' facts change (plans, preferences,
numbers, where things are). Leave it off for one that mostly answers "how
many" or "list everything" questions: the reader then skips "earlier"
items it should have counted.

