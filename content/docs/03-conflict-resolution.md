# Verbatim handling and conflict resolution

## The design principle: store verbatim, index richly, decide at read time

NoMem's core design choice is that the stored record of a conversation is
never rewritten by a model. Where an LLM-based memory system (Mem0's
default mode, Zep, Letta) sends new messages to an LLM that extracts and
merges "facts" — replacing the original wording with the model's summary of
it — NoMem keeps the exact text of every message (`Message.content` in
`nomem/models.py`) and builds *annotations beside it*: entities, resolved
dates, slot facts, importance scores, conflict links. The annotations are
derived data that can be recomputed or discarded; the original text never
is.

This has three consequences that matter for how the system behaves:

1. **An extraction mistake is never permanent.** If a rule misreads a
   sentence, the sentence itself is still there, intact, for the next
   search or the next rule change to read correctly.
2. **Nothing is thrown away on a guess about what matters later.** An
   LLM extractor at write time has to decide, once, what's worth keeping.
   NoMem defers that decision to read time, when an actual query exists to
   judge relevance against (see [01-architecture.md](01-architecture.md)'s
   read path and [02-retrieval-and-reranking.md](02-retrieval-and-reranking.md)).
3. **When summarization does happen, it's extractive, not generative.**
   `nomem.compactor.ExtractiveCompactor` folds turns that fall out of the
   recent window into a short summary made of *quoted sentences selected
   from the original text* (`_Sentence`, `_render` in `nomem/compactor.py`)
   — never a paraphrase. There is deliberately no `LLMCompactor`, and the
   project's standing rule (`docs/decisions.md`, 2026-11-28) is that there
   will not be one: "NoMem makes no LLM calls, anywhere."

Facts extracted from the text (`nomem.annotate.extract_slots`) are
*presented alongside* the verbatim record (the "Known facts" card in
`build_context()`), not in place of it. A fact can always be traced back to
the message that said it (`Slot` rows carry the source message), and
`fact_history()` can show every value a slot has ever held, including
superseded ones.

## Surfacing conflicts instead of resolving them

When a user's statements change over time — a new address, a changed flight
time, a different number of kids — NoMem does not pick a winner or silently
overwrite the old memory. Both memories are kept; a link is made between
them (`SQLiteStore.add_conflict`); and when the older one is retrieved, it
is shown with a `[CONFLICT: ...]` marker naming what changed and when,
leaving the decision about what's current to the agent's own model, which
has the full context (including both dates) to make that call correctly.
This mirrors the verbatim-storage philosophy: NoMem's job is to surface
everything relevant with enough structure to interpret it, not to make the
interpretive judgment itself.

## The contradiction detectors

All detection is rule-based — `nomem/conflicts.py`, `nomem/scope.py` — and
runs once, synchronously, on every write (step 5 of the write path in
[01-architecture.md](01-architecture.md)). There is no model in this path.

| Detector | Catches | Example |
| --- | --- | --- |
| `slot` | A single-valued fact gets a new value, or a `likes`/`dislikes` entry is negated | "I live in Pune" ... "I moved to Bangalore" |
| `frame` | The same sentence shape with a different number, time, date or name | "I have 2 kids" ... "I have 3 kids" |
| `update` | An update cue ("moved", "postponed", "now", "actually", "instead", "transferred", "went up", ...) plus a shared topic word and a changed value of the same kind, from the same speaker | "My flight leaves at 9am" ... "Actually my flight got moved to 11am" |
| `update` (ending) | The speaker quits, stops, sells or trades in something an earlier present-tense statement of theirs named, or the thing itself died/broke | "I'm on the keto diet" ... "I stopped keto" |
| `negation` | A negated statement about the speaker, with a "news" cue ("anymore", "no longer", "actually"), whose topic words all appear in an earlier present-tense statement | "I have a car" ... "I don't have a car anymore" |

Values compared include numbers (word forms like "two cars" are normalized
to match "2 cars"), ordinals ("the 7th floor"), times, weekdays, upcoming
dates and proper-noun-like names (including lowerCamelCase and handle-like
strings such as "iPhone" or "nightowl42"). Two guards keep near-identical
but unrelated statements apart: a statement that *adds* rather than
*replaces* ("I'm also reading X now") is never treated as an update, and a
shared word qualified by a different modifier on each side ("piano
practice" vs. "swimming practice") is treated as naming two different
things, not a change to the same thing.

Each clause is first read for scope (`nomem/scope.py`, ConText/NegEx-style,
from clinical NLP): is it negated, hypothetical, about someone else, a
one-off occasion, or hedged ("I think...", "maybe...")? This keeps "if I get
the job I'll move to Berlin" and "my sister isn't vegetarian" from
triggering a conflict or a fact write at all. **Safety slots** (`allergy`,
`intolerance`, `medication`, `diet`, `accessibility`) are handled more
strictly: closing one always surfaces a visible conflict rather than a
silent update, a hedged mention is still recorded, and a hedged negation
links a conflict but keeps the original fact visible too, rather than
dropping it on an uncertain statement.

## Three rounds of rules, measured against sealed held-out sets

The project's methodology for tuning these rules (`docs/decisions.md`,
stated as a standing rule): **tune on one set, then write a fresh held-out
set before changing the rules again, and measure it exactly once.** This
keeps a rule-based system honest about overfitting in the same way a
held-out test set does for a trained model.

1. **Round one (PRs #3, #4, late November 2026).** The original slot,
   frame and update-cue detectors. Caught plural, weekday-schedule and
   wording-change contradictions. A fresh held-out set (written after round
   one, before round two) went from 11/25 caught to 19/25, 0 false flags.
2. **Round two / "round three" in the commit history (PR #40, 7 December
   2026).** A further set of rules (the "ending" sub-detector among them).
   On a fresh held-out set of 30 updates + 30 look-alike controls, written
   and committed *before* this round, caught 21 of 30 with 0 false flags
   (up from 14 of 30 on the same set before the round). On real LoCoMo chat
   (5,882 turns), the rules flag 3 pairs.
3. **Negation round (PR #42, 11 December 2026).** Added `nomem/scope.py`'s
   ConText-style scope detection and the `negation` detector, plus the
   safety-slot handling above. On a sealed set of 20 negated updates + 20
   look-alike controls (someone else, a hypothetical, one occasion, a
   different thing, "not only" — written before this round), caught 19 of
   20 with 0 false flags (up from 2 of 20 before). On 8 safety-slot pairs:
   7 caught, 0 false flags. Re-measuring the round-two 30-case set after
   this round (its misses — "pushed to", "got promoted", "I'm engaged now"
   — were incidentally fixed) brought it to 25 of 30.

Current numbers, as recorded in `docs/decisions.md` and
`docs/facts-and-conflicts.md`: the round-two held-out set stands at **21 of
30 caught, 0 of 30 false flags**; the negation held-out set stands at **19
of 20 caught, 0 of 20 false flags**. Still missed, as of this writing: a
change of referenced person ("my dad" -> "my wife"), changes sharing no
topic word ("I bank with Barclays" ... "I moved my account to Monzo"), "in
the morning" -> "in the evening", and a negation followed by a time phrase
with no news cue ("I came off sertraline last month").

## Related, lower-confidence signal: latest-mention labels

Many real updates don't match any of the detectors above — two retrieved
memories that both mention a number that changed, with nothing that reads
as an explicit "update" statement (e.g., "$350,000" in August, then
"remember when I got pre-approved for $400,000?" in November). For this,
`nomem/updates.py`'s `mention_labels()` offers a purely lexical, optional
signal: when `NoMem(update_labels=True)`, retrieved memories that share
topic words and were said on different days are ordered oldest-to-newest
and labeled `(latest mention of this)` / `(earlier mention; a later one
exists)`. This is not a conflict detector — it makes no confidence
judgment and creates no `[CONFLICT: ...]` link — just a hint to the reading
model about recency. It is off by default because it helps one class of
question (knowledge-update: 75.6 -> 84.6 on LongMemEval) and hurts another
(multi-session counting: 66.2 -> 63.2, because the reader started skipping
"earlier" items it should have counted toward a total). See
[04-benchmarks.md](04-benchmarks.md) for the full before/after table.
