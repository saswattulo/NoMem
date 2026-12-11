# Benchmark trajectory

Every change on the LLM-free roadmap is followed by `python benchmarks/run_all.py`.
LoCoMo: 1,531 answerable questions (categories 1-4), 1,000-token context, `ApproxCounter`.
"R@k" = evidence turn in the top-k search results; "ctx" = evidence turn in the final budgeted context.
Scale rows use synthetic chat with 8 planted facts; latency is per `build_context(query=...)`.

| Step | R@5 | R@10 | ctx | multi-hop ctx | temporal ctx | open-dom ctx | single-hop ctx | query p50 @10k | query p50 @50k | planted @50k | invariants |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0. Baseline (main: FTS5 only) | 50.9 | 58.4 | 52.5 | 25.0 | 60.8 | 27.9 | 61.2 | 34.9 ms | 189.6 ms | 7/8 | 500/500 |
| 1. Read only as many recent turns as the budget can hold | 50.9 | 58.4 | 52.5 | 25.0 | 60.8 | 27.9 | 61.2 | 0.8 ms | 1.6 ms | 7/8 | 500/500 |
| 2a. Ablation: keyword only through the new fusion path | 50.9 | 58.4 | 52.5 | 25.0 | 60.8 | 27.9 | 61.2 | | | | |
| 2b. Ablation: + importance prior | 53.2 | 59.6 | 54.5 | 26.8 | 64.9 | 28.9 | 62.5 | | | | |
| 2c. Ablation: keyword + entity ranker (no df cap) | 40.0 | 54.9 | 41.7 | 17.3 | 51.8 | 25.7 | 47.6 | | | | |
| 2d. Ablation: keyword + entity ranker, entities in >2% of turns ignored | 51.2 | 58.6 | 52.8 | 24.8 | 61.2 | 28.2 | 61.6 | | | | |
| 2e. Ablation: keyword + time ranker | 52.5 | 59.5 | 54.1 | 24.6 | 61.9 | 28.4 | 63.6 | | | | |
| 2f. Ablation: keyword + neighbouring-turn ranker | 53.4 | 62.0 | 54.8 | 25.8 | 60.4 | 27.6 | 65.2 | | | | |
| 2. Annotations + hybrid retrieval (all rankers, RRF, importance, dedup, dated recall) | 56.5 | 63.1 | 57.7 | 27.5 | 65.3 | 29.9 | 67.8 | 1.1 ms | 2.4 ms | 7/8 | 500/500 |
| 3a. Ablation: + slot ranker at weight 1.0, any subject | 54.8 | 62.4 | 55.9 | 26.4 | 65.0 | 28.9 | 65.1 | | | | |
| 3b. Ablation: + slot ranker, subject-filtered, weight 0.5 | 56.3 | 63.2 | 57.3 | 27.4 | 65.0 | 28.2 | 67.5 | | | | |
| 3c. Ablation: + state card listing every current fact | 56.3 | 63.2 | 56.6 | 26.6 | 63.7 | 27.6 | 66.9 | | | | |
| 3. Slot ranker + query-relevant state card + superseded-fact notes | 56.3 | 63.2 | 57.3 | 27.4 | 65.0 | 28.2 | 67.4 | 2.2 ms | 2.7 ms | **8/8** | 500/500 |
| 4a. Ablation: extractive summary slice on (summary_ratio 0.1) | 56.3 | 63.2 | 56.4 | 26.5 | 63.7 | 27.6 | 66.7 | | | | |
| 4. Extractive compactor, opt-in (summary_ratio default 0); invariants now randomise facts/summary ratios | 56.3 | 63.2 | 57.3 | 27.4 | 65.0 | 28.2 | 67.4 | 1.3 ms | 4.2 ms | 8/8 | 500/500 |
| 5a. Ablation: + HashingEmbedder (char n-gram hashing, no model), vector weight 1.0 | 51.9 | 58.4 | 53.1 | 23.7 | 60.4 | 25.6 | 63.0 | | | | |
| 5b. Ablation: + HashingEmbedder, vector weight 0.5 | 53.6 | 61.3 | 54.7 | 24.7 | 62.5 | 26.3 | 64.7 | | | | |
| 5. Optional embedder interface (off by default); neighbour boost reworked as a share of the seed's score | 56.4 | 63.6 | 57.3 | 27.3 | 65.0 | 28.2 | 67.4 | 1.4 ms | 2.6 ms | 8/8 | 500/500 |
| 6. Docs, examples, slot-synonym fix ("for a living" now maps to job, not location), v0.2.0 | 56.4 | 63.6 | 57.3 | 27.3 | 65.0 | 28.2 | 67.4 | 1.8 ms | 2.8 ms | 8/8 | 500/500 |
| 7a. Ablation: + Model2Vec potion-base-8M, vector weight 1.0 (old default) | 53.9 | 61.6 | 54.9 | 26.3 | 64.7 | 29.7 | 63.5 | 4.3 ms | 5.8 ms | 8/8 | 500/500 |
| 7b. Ablation: Model2Vec vector-only (every other ranker at 0) | 41.7 | 49.3 | 43.1 | 20.2 | 54.1 | 26.2 | 48.3 | | | | |
| 7c. Ablation: + Model2Vec, vector weight 0.5 | 55.9 | 63.8 | 56.9 | 26.8 | 65.8 | 29.8 | 66.4 | | | | |
| 7d. Ablation: + Model2Vec, vector weight 0.25 | 57.1 | 64.7 | 58.3 | 27.3 | 66.5 | 30.0 | 68.4 | | | | |
| 7e. Ablation: + Model2Vec, vector weight 0.1 | 57.9 | 65.0 | 58.9 | 29.0 | 66.4 | 31.1 | 68.9 | | | | |
| 7f. Ablation: keyword only, ranker pool 50 -> 100 | 56.8 | 64.0 | 57.6 | 27.4 | 65.1 | 28.2 | 68.0 | | | | |
| 7g. Ablation: + Model2Vec, vector weight 0.15, pool 200 | 58.7 | 66.5 | 59.7 | 29.8 | 66.8 | 31.1 | 70.0 | | | | |
| 7h. Ablation: + HashingEmbedder at the new defaults | 57.6 | 65.2 | 58.5 | | | | | | | | |
| 7. Defaults: vector weight 1.0 -> 0.15, ranker pool 50 -> 100. **Keyword only** (no embedder) | 56.8 | 64.0 | 57.6 | 27.4 | 65.1 | 28.2 | 68.0 | 1.5 ms | 3.1 ms | 8/8 | 500/500 |
| 7. Same defaults **+ Model2Vec potion-base-8M** (`run_all.py --embedder model2vec`) | **58.6** | **66.0** | **59.7** | 29.1 | 67.1 | 31.1 | 70.1 | 3.5 ms | 7.1 ms | 8/8 | 500/500 |
| 8. Contradiction detection (slot / frame / update-cue conflicts, markers on retrieved memories, previous value on the state card). **Keyword only** | 56.8 | 64.0 | 57.6 | 27.4 | 65.1 | 28.2 | 68.0 | 1.3 ms | 2.7 ms | 8/8 | 500/500 |
| 8. Same **+ Model2Vec potion-base-8M** | 58.6 | 66.0 | 59.7 | 29.1 | 67.1 | 31.1 | 70.1 | 2.5 ms | 5.2 ms | 8/8 | 500/500 |


Step 8 leaves retrieval untouched (identical recall) and costs ingest speed:
50k-message ingest 4,649 -> 3,860 msg/s keyword only, 3,027 -> 2,693 msg/s with
Model2Vec. Invariant trials now also mix in statements that contradict each other.

Updated-facts benchmark (`updates_bench.py`, same numbers with and without Model2Vec):

| Step | Tuned: detected | Tuned: false flags | Held-out: detected | Held-out: false flags | LoCoMo pairs flagged (5,882 turns) |
| --- | --- | --- | --- | --- | --- |
| 8a. First version: cue anywhere in the sentence, one shared topic word needs 0.6 | 29/40 | 0/30 | | | |
| 8b. Lower bar for one shared topic word, strong cues add confidence, "Correction:" no longer read as a speaker | 40/40 | 0/30 | | | 61 (all wrong on inspection) |
| 8c. Changed value must sit in the clause with the cue; sentence-initial words and greeted names ("Hey John") are not values; only upcoming dates can be "moved"; "new" is not a cue | 40/40 | 0/30 | | | 5 |
| 8d. Generic "my X is Y" slot changes count only when both sides look like values | 40/40 | 0/30 | 16/20 | 1/20 | 2 |
| 9a. Fresh held-out set (25 updates, 25 controls) written and committed before any change; the old held-out set becomes the dev set. Baseline on it: | 40/40 | 0/30 | dev 16/20, fresh **11/25** | dev 1/20, fresh 0/25 | 2 |
| 9b. Singular/plural stemming of topic words and frames; frames per clause | 40/40 | 0/30 | dev 18/20 | dev 2/20 | 3 |
| 9c. A fact about someone else ("my friend works at ...") never conflicts with one about the speaker | 40/40 | 0/30 | dev 19/20 | dev 1/20 | 3 |
| 9d. Wording change with no value after a strong cue, first version (content-word sets) | 40/40 | 0/30 | dev 20/20 | dev 1/20 | 45 (all wrong) |
| 9e. Wording change only between short, plain, first-person statements that line up word for word around one swapped phrase | 40/40 | 0/30 | dev 20/20 | dev 1/20 | 2 |
| 9. Measured once on the fresh held-out set | | | **fresh 19/25** | **fresh 0/25** | 2 |

The held-out set was written after 8d and never tuned on. Its misses: a weekday
plan ("on Wednesday" is read as last Wednesday), a change with no value
("by car" -> "by train"), and two singular/plural mismatches ("bank"/"banks",
"1 dog"/"2 dogs"). Its false flag: "I'm learning French" -> "I'm learning to cook
Thai food now".

Step 9 (weekday schedules are compared by name rather than dated, alongside 9b-9e)
lifted the fresh held-out set from 11/25 to 19/25 with no false flags, with and
without Model2Vec. Its remaining misses: numbers as words ("one car" / "two
cars", "one sibling" / "two siblings"), ordinals ("the 1st" / "the 5th", "3rd" /
"7th floor"), a lower-camel-case brand ("iPhone" / "Pixel"), and "these days"
as the only cue for a wording change ("tea" / "coffee"). LoCoMo recall, planted
facts and invariants are unchanged; 50k-message ingest is ~3,100 msg/s keyword
only (was ~3,860) and ~2,260 with Model2Vec (was ~2,690), since sentences with a
strong cue but no value are now checked too.

Step 11, third round of contradiction rules. Before any change, two new sets
of 30 updates and 30 look-alike controls were written and committed together
(`HELDOUT3_*`, `HELDOUT4_*`). The first one's baseline misses were looked at,
so it became a dev set (dev3); the second stayed sealed and was measured once
at the end. The 25-case held-out set of step 9 is now dev2.

| Step | Tuned | Dev (20) | Dev2 (25) | Dev3 (30) | Fresh held-out (30) | LoCoMo pairs flagged |
| --- | --- | --- | --- | --- | --- | --- |
| 11a. Baseline (main at 0.5.0 + #33-#36) | 40/40, 0/30 ff | 20/20, 1/20 ff | 20/25, 0/25 ff | 14/30, 2/30 ff | **14/30, 0/30 ff** | 3 |
| 11b. Counts in words ("two cars" = "2 cars") and ordinals ("7th") are values | 40/40 | 20/20 | 24/25 | 18/30, 2/30 ff | | 3 |
| 11c. Lower-camel-case and handle-like names; last weekday of the month is a schedule; more cues (transferred, upgraded, went up, raised, traded in, from next week ...); "these days"/"nowadays" carry a one-word swap; a name's last word ("University") stays a topic word; "also"/"another" never replaces; a shared word with different modifiers ("piano practice" / "swimming practice") is two things | 40/40 | 20/20, 1/20 ff | 25/25 | 21/30, 0/30 ff | | 3 |
| 11d. Endings: "I quit / stopped / gave up / sold / traded in X" link to the latest earlier present-tense first-person statement naming X | 40/40 | 20/20, 1/20 ff | 25/25 | 24/30, 0/30 ff | | 3 |
| 11. Measured once on the fresh held-out set | | | | | **21/30, 0/30 ff** | 3 (same 3 pairs as before) |

Same numbers with and without Model2Vec. Fresh held-out misses, for the next
round (that set is now dev4): change verbs the rules don't know ("was pushed
to", "got promoted", "I got an iPhone, the Samsung died", "I'm engaged now"),
a change of person ("my dad" -> "my wife"), "they moved the concert" (read as
someone else's fact), "morning" -> "evening" with "mornings" in the reason,
"9th floor" next to "we moved", and "LastPass" -> "Bitwarden" with no shared
word. Write cost: conflict detection takes about 0.1 ms more per message
(LoCoMo ingest, keyword only).

Step 12, negation, hedge and experiencer scope (ConText-style, no model).
Before any change, a negation set was written and committed
(`benchmarks/negation_sets.py`): 36 negated updates and 36 look-alikes as a
dev set, and 20 + 20 sealed, measured once before the changes and once at the
end. Look-alikes are negations about someone else ("My sister isn't
vegetarian"), inside a hypothetical ("If I didn't live in Pune, I'd ..."),
limited to one occasion or setting ("I didn't drink coffee this morning", "I
don't use a wheelchair at home"), about a different thing ("I'm not allergic
to dogs"), or pseudo-negations ("I'm not only single", "I can't wait to ...").
Safety-slot pairs (allergies, intolerances, medication, diet, accessibility)
are counted on their own.

| Step | Negation dev (36 + 36) | Safety dev (13 + 13) | Dev4 (30) | Older sets | Negation held-out (20 + 20) | LoCoMo pairs flagged |
| --- | --- | --- | --- | --- | --- | --- |
| 12a. Baseline (main at 0.6.0) | 2/36, 0/36 ff | 0/13 | 21/30, 0/30 ff | tuned 40/40, dev 20/20, dev2 25/25, dev3 24/30 | **2/20, 0/20 ff** | 3 |
| 12b. Slots read with scope cues: negated clauses close the matching slot value, hypotheticals and other people give no fact, hedges give none except on safety slots; new relationship, medication, intolerance and accessibility slots, "I joined <Name>" | 18/36, 0/36 ff | 12/13 | 22/30 | same | | 3 |
| 12c. Negation detector for facts with no slot (news cue such as "anymore" required, not modal, all topic words in an earlier present-tense statement). Without the news-cue rule LoCoMo got 53 false links ("don't give up") | 36/36, 0/36 ff | 13/13 | 22/30 | same | | 3 |
| 12d. Update verbs from the dev4 misses: "pushed to", "promoted", rank words as values, "the Samsung died" | 36/36 | 13/13 | 25/30, 0/30 ff | same | | 3 |
| 12e. Hypothetical sentences skip the frame and update detectors; hedged ones skip frames and lose 0.2 update confidence | 36/36 | 13/13 | 25/30 | same | | 3 |
| 12. Measured once on the sealed negation set | | | | | **19/20, 0/20 ff** (safety 7/8, 0/8 ff) | 3 (same 3 pairs) |

The one held-out miss is "I came off sertraline last month": the time phrase
after the drug name stops the negated slot, and the sentence has no news cue
for the negation detector. The sealed set was written by the same session that
then wrote the rules, before any rule existed, so it is held out from tuning
but not blind. Keyword only. Write cost: LoCoMo add p50 0.68 -> 0.80 ms
(scope cues are cached per sentence); LoCoMo R@5 61.9 -> 62.2, ctx 77.2 ->
77.3. LongMemEval (470, keyword only): search recall unchanged, build_context
ctx 77.8 -> 77.4 (preference 57.8 -> 54.4 on 30 questions, about one
question; the state card now carries the new slots). Every one of the
189,515 unique LongMemEval turns goes through `extract_slots` without error.

Step 7 held-out check: tuned weights also win on each half of LoCoMo separately
(conversations 0-4: R@5 55.5 -> 59.4 vs old Model2Vec settings; conversations 5-9:
52.3 -> 57.9), so the gain is not an artefact of tuning on all ten. Model2Vec
writes run at ~1,500 msg/s (one embedding per message) vs ~4,000 msg/s keyword only.

## LongMemEval (step 10)

Step 10 adds `longmemeval_bench.py` as a second retrieval benchmark, so later
changes are not tuned to LoCoMo alone. No defaults were changed for it: these
are the step 9 defaults, measured as they are. All 470 answerable questions of
`longmemeval_s` (231,606 turns in total, one fresh NoMem per question),
1,000-token context, `ApproxCounter`, each question asked at its own date.
"Session R@k" = share of evidence sessions among the top-k sessions; "all@5" =
questions with every evidence session in the top 5; "turn R@k" = share of
evidence turns among the top-k turns; "ctx" = evidence turn text in the final
context.

| Config | Session R@5 | Session R@10 | all@5 | Turn R@5 | Turn R@10 | ctx | search p50 | add p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Keyword only | 89.9 | 94.7 | 82.1 | 52.7 | 74.5 | 41.1 | 6.8 ms | 2.4 / 38.3 ms |
| + Model2Vec potion-base-8M | **92.1** | **95.8** | **85.1** | **55.9** | **77.2** | **44.2** | 11.3 ms | 2.7 / 52.2 ms |

By question type (turn R@5 / ctx, keyword only -> + Model2Vec):

| Type | n | Session R@5 | Turn R@5 | ctx |
| --- | --- | --- | --- | --- |
| single-session-user | 64 | 98.4 -> 100.0 | 85.9 -> 90.6 | 78.1 -> 82.8 |
| single-session-assistant | 56 | 100.0 -> 100.0 | 76.8 -> 76.8 | 16.1 -> 19.6 |
| single-session-preference | 30 | 73.3 -> 73.3 | 40.0 -> 38.3 | 36.7 -> 35.0 |
| multi-session | 121 | 83.7 -> 88.1 | 35.1 -> 39.2 | 31.4 -> 34.5 |
| knowledge-update | 72 | 98.6 -> 99.3 | 54.2 -> 52.5 | 44.7 -> 43.1 |
| temporal-reasoning | 127 | 86.2 -> 88.8 | 44.1 -> 51.2 | 41.7 -> 47.8 |

Where NoMem is weak on LongMemEval (not fixed here, reported only):

- **Context recall trails search recall by a lot** (44.2 vs turn R@10 77.2).
  `build_context` takes only `retrieval_top_k=5` hits into a slice of 30% of
  the budget (~300 tokens at 1,000), and LongMemEval turns are long. Worst on
  single-session-assistant: the evidence is found (turn R@10 95) but the
  assistant turn rarely fits (ctx 20). At a 4,000-token budget ctx only rises
  to 50.2 (keyword only, 100-question spread), because the top-5 cap still binds.
- **Preference questions** ("can you suggest...") are the weakest type: turn
  R@5 38-40, session R@5 73. The evidence is something the user said about
  themselves in other words; Model2Vec does not close the gap.
- **Multi-session questions** need several sessions at once: only 64.5%
  (72% with vectors) get every evidence session into the top 5, and turn R@5
  is 35-39.
- **Temporal-reasoning** turn R@5 is 44-51; vectors help most here (+7).
- **Writes on long turns are slow.** Ingest runs at ~130 turns/s here vs
  ~2,800 msg/s on short synthetic chat. Profiling 3 haystacks before step 9:
  contradiction detection was ~55% of `add()` time on long turns
  (`conflicts.sentence_values` / `clause_values`), then annotation (date
  parsing, simhash). Step 9's rules tripled the slow tail here: add p95
  12.4 -> 38.3 ms keyword only (13.4 -> 52.2 ms with Model2Vec), with no
  change to LoCoMo's add p95 (~1.5 ms), whose turns are short.
- **A crash, now fixed:** `add()` raised `ValueError` on text like "Rome was
  founded 4000 years ago" (the year left datetime's range). Out-of-range
  relative dates are now skipped.

Measured on main after step 9 (merged). Recall is identical to a run on step 8;
context recall moves by up to 3.4 points per type because conflict markers now
take some of the budget. LoCoMo, stress, invariants and the updated-facts
benchmark are unchanged by step 10 (same numbers as step 9, with and without
Model2Vec).

## Flexible archival slice (step 11)

Before step 11 retrieved memories got a fixed 30% of the post-core budget, and
a match that didn't fit was skipped, even when the recent window held only
older, unrelated turns. LongMemEval showed the cost: the right turn was often
found but too long to fit (single-session-assistant: turn R@10 93, ctx 16).

Now the slice can stretch, up to `archival_max_ratio` (default 0.8) of the
budget, taking tokens from the oldest turns of the recent window. `max_tokens`
is still a hard cap (0 violations in 500 randomised trials, which now also
vary `archival_max_ratio`). Rules:

1. The fixed slice is filled first exactly as before; stretching only adds
   matches that it passed over, best first, so it never displaces one.
2. Only for direct matches: never for a turn found only as the neighbour of
   another match (`context` ranker), and never for a turn the window already
   shows with the fixed slice (that would just move it).
3. Every stretch is logged: `slice stretched 31 -> 55 tok, taken from the recent window`.

Rule 2 came from the README demo, where a first version stretched for a
neighbour-only turn and dropped a more useful recent one. It costs nothing on
either benchmark.

LoCoMo is flat for any ceiling from 0.45 to 0.8. 0.6 was proposed first (it
leaves 40% of the budget for recent conversation); the default is 0.8 by
Saswat's choice, after seeing that LongMemEval gains more from it.

| Ablation (keyword only) | LoCoMo ctx | LongMemEval ctx (100-q spread) |
| --- | --- | --- |
| 11a. Fixed slice (`archival_max_ratio=0.3`, old behaviour) | 57.6 | 42.0 |
| 11b. Stretch in rank order, one pass, ceiling 0.6 | 58.1 | 43.7 (single-session-user 75 -> 61: a long wrong match at rank 1 crowded out short right ones) |
| 11c. Two passes (fill fixed slice first, then stretch), ceiling 0.45 | 58.1 | 48.2 |
| 11d. Two passes, ceiling 0.6 | 58.1 | 49.9 |
| 11e. Two passes, ceiling 0.8 | 58.1 | 54.4 |
| 11f. Two passes, ceiling 0.6, stretch only for the top half of ranks | 57.6 | 44.2 |
| 11g. Two passes, ceiling 0.6, direct matches only (rule 2) | 58.1 | 49.9 |
| 11. Two passes, ceiling 0.8, direct matches only (rule 2) | **58.1** | **54.4** |

Full runs at the step 11 defaults (search recall is unchanged; only what
reaches the context moves):

| Benchmark | Keyword only: ctx before -> 0.6 -> **0.8** | + Model2Vec: ctx before -> 0.6 -> **0.8** |
| --- | --- | --- |
| LoCoMo (1,531 q) | 57.6 -> 58.1 -> **58.1** | 59.7 -> 59.9 -> **59.9** |
| LongMemEval (470 q) | 41.1 -> 47.7 -> **50.0** | 44.2 -> 51.1 -> **53.2** |
| single-session-user | 78.1 -> 84.4 -> 85.9 | 82.8 -> 89.8 -> 89.8 |
| single-session-assistant | 16.1 -> 41.1 -> 57.1 | 19.6 -> 41.1 -> 60.7 |
| single-session-preference | 36.7 -> 40.0 -> 40.0 | 35.0 -> 38.3 -> 38.3 |
| multi-session | 31.4 -> 34.4 -> 34.8 | 34.5 -> 38.1 -> 38.1 |
| knowledge-update | 44.7 -> 52.1 -> 52.8 | 43.1 -> 51.9 -> 50.5 |
| temporal-reasoning | 41.7 -> 44.1 -> 44.1 | 47.8 -> 50.8 -> 50.8 |

Stress, invariants and the updated-facts benchmark are unchanged. Context
recall is still well below turn R@10 (50.0 vs 74.5): `retrieval_top_k=5` still
caps how many matches are considered. At 0.8 a long match can leave only 20%
of the budget for recent conversation; set `archival_max_ratio=0.6` to keep more.

## Score fusion (step 12)

PR #8 found that LongMemEval's turn-level gap to Mem0 came from fusion:
rank-only RRF let long turns that repeat a query word outvote a short turn
that is semantically right. Step 12 replaces it with score fusion and adds a
long-turn penalty. Tuned on LoCoMo plus the usual 100-question LongMemEval
spread, then checked once on a **held-out** set of 124 LongMemEval questions
(every third answerable question not in the 100).

Search R@5, Model2Vec potion-base-8M unless marked:

| Step | LoCoMo R@5 | LME turn R@5 | LME session R@5 |
| --- | --- | --- | --- |
| 12a. Before (RRF, vector 0.15, context 0.2) | 58.6 | 57.1 | 92.8 |
| 12b. Score fusion: BM25 / best BM25 + raw cosine, vector 1.0 | 59.7 | 67.2 | 92.8 |
| 12c. + BM25 share squared | 60.7 | 69.4 | 92.5 |
| 12d. + context lift only for same-role neighbours | 60.7 | 70.6 | 92.5 |
| 12e. + long-turn penalty `(400/len)**0.3` | 60.7 | 77.7 | 92.5 |
| 12f. Ablation: penalty 0.5 (single-session-assistant 81.8 -> 72.7) | 60.7 | 78.3 | 92.9 |
| 12g. Ablation: penalty with pivot 800 chars | 60.7 | 73.7 | 91.9 |
| 12h. Ablation: cosine min-max normalised instead of raw | 57.4 | 79.2 | 95.3 |
| 12i. Ablation: vector weight 1.5 (held-out 76.5 vs 76.1: not adopted) | 61.4 | 79.8 | 94.1 |
| 12j. Ablation: no context lift | 56.4 | 69.6 | 92.8 |
| 12. + context weight 0.2 -> 0.35 (**new defaults**) | **62.3** | **77.7** | 92.5 |
| 12. Same, keyword rules only (no embedder) | 59.6 | 72.0 | 88.2 |

Held-out 124 LongMemEval questions (never used for tuning), turn R@5:

| | Before | Step 12 |
| --- | --- | --- |
| + Model2Vec | 55.6 | **76.1** |
| Keyword only | 52.1 | **71.4** |
| Step 12 without the long-turn penalty | | 71.0 |

Full `run_all.py` at the new defaults:

| Benchmark | Keyword only: before -> after | + Model2Vec: before -> after |
| --- | --- | --- |
| LoCoMo R@5 | 56.8 -> **59.6** | 58.6 -> **62.3** |
| LoCoMo R@10 | 64.0 -> 67.8 | 66.0 -> 70.3 |
| LoCoMo context recall | 58.1 -> 60.8 | 59.9 -> 63.4 |
| LongMemEval turn R@5 | 55.2 -> **72.0** | 57.1 -> **77.7** |
| LongMemEval turn R@10 | 74.6 -> 79.0 | 75.6 -> 85.7 |
| LongMemEval session R@5 | 89.1 -> 88.2 | 92.8 -> 92.5 |
| LongMemEval context recall | 54.4 -> 70.6 | 55.8 -> 75.7 |
| single-session-user turn R@5 | 85.7 -> 82.1 | 78.6 -> 82.1 |
| single-session-assistant | 63.6 -> 81.8 | 63.6 -> 81.8 |
| single-session-preference | 41.7 -> 50.0 | 41.7 -> 66.7 |
| multi-session | 40.5 -> 53.1 | 42.8 -> 63.5 |
| knowledge-update | 59.4 -> 87.5 | 59.4 -> 90.6 |
| temporal-reasoning | 50.6 -> 76.5 | 59.3 -> 82.1 |
| search p50 (LME) | 6.8 -> 6.7 ms | 11.4 -> 11.0 ms |

All 470 LongMemEval questions (`--longmemeval-limit 0`), before (step 11)
-> after:

| | Keyword only | + Model2Vec |
| --- | --- | --- |
| Turn R@5 | 52.7 -> **72.4** | 55.9 -> **78.5** |
| Session R@5 | 89.9 -> 89.7 | 92.1 -> **93.3** |
| Context recall | 50.0 -> **70.3** | 53.2 -> **76.5** |
| single-session-user turn R@5 | 91.4 | 94.5 |
| single-session-assistant | 83.9 | 82.1 |
| single-session-preference | 44.4 | 51.1 |
| multi-session | 58.3 | 69.2 |
| knowledge-update | 86.6 | 91.7 |
| temporal-reasoning | 69.8 | 76.6 |
| search p50 / p95 | 5.3 / 7.2 ms | 9.0 / 15.5 ms |

Stress (planted 8/8 at every scale), 500/500 invariants and the
updated-facts benchmark are unchanged. Session R@5 dips slightly (0.3-0.9);
LoCoMo multi-hop keyword-only dips 27.3 -> 26.7. `RetrievalConfig.legacy()`
restores the old ranking.

Hardening in the same step (tests in `tests/test_retrieval_robust.py`): the
slot ranker no longer returns messages from another session of the same
user; a failing embedder no longer loses the message or fails search; vectors
of another size are skipped with a warning; NaN vectors are neutralised; the
vector cache no longer keys on `id(store)` (reused after garbage collection);
queries keep their 64 longest distinct words; `RetrievalConfig` is validated.

## Assistant cue (step 13)

After step 12, Mem0 still led on single-session-assistant questions (90.9 vs
81.8 turn R@5 on the 100-question spread): the answer sits in an assistant
reply, often a long one, and the long-turn penalty plus the same-role
context rule let the user's question (which shares more of the query's
words) rank above it.

Tried first, and dropped: indexing every turn over 800 characters a second
time as ~400-character passages (keyword and vector), with a turn scored by
the better of itself and its best passage, the passage exempt from the
length penalty. On all 470 questions it cost the user-fact categories much
more than it gained (turn R@5 78.5 -> 64-76 depending on weight; preference
51 -> 33-44, multi-session 69 -> 48-64), because LongMemEval's haystacks are
full of long ShareGPT replies whose passages then match. Even applied only
to questions about the assistant, it gained at most 1 of the 56
single-session-assistant questions, while tripling the vector rows and FTS
entries per long turn.

What worked is a query cue (`annotate.asks_about_assistant`): past-tense
verbs after "you" ("you recommended", "did you suggest") or "our previous /
last conversation". When it fires, assistant turns' scores are multiplied by
`assistant_cue_boost` (1.6) and the reply next to a matching user turn gets
the context lift despite its role. "Remind me" and "we talked about" alone
don't fire it, since they also ask for the user's own facts. It fires on
51 of the 56 single-session-assistant questions and on none of LongMemEval's
other 414 answerable questions or LoCoMo's 1,986.

Tuned (boost 1.6; 1.6-2.0 is flat) on the 100-question spread, then checked
on the 124 held-out questions and on all 470:

| Turn R@5, + Model2Vec | Spread (100) | Held-out (124) | All 470 |
| --- | --- | --- | --- |
| single-session-assistant, before | 81.8 | 80.0 | 82.1 |
| single-session-assistant, after | **90.9** | **86.7** | **89.3** |
| Overall, before | 77.7 | 76.1 | 78.5 |
| Overall, after | **78.7** | **76.9** | **79.3** |

Keyword only, all 470: single-session-assistant 83.9 -> 87.5, overall
72.4 -> 72.9 (the spread is unchanged at 72.0). Every other question type,
LoCoMo (62.3 / 59.6 R@5), stress (planted 8/8, 0 of 500 invariant
violations) and the updated-facts benchmark are unchanged. LongMemEval
context recall through `build_context` rises 75.7 -> 77.7; packed search
results (`mem0_bench.py --system nomem`) dip 86.3 -> 85.3, as the assistant
turns that now rank higher are longer and fewer fit in 1,000 tokens.

Mem0 (OSS 2.2.1, `infer=False`, potion) on all 56 single-session-assistant
questions through `mem0_bench.py`'s harness: turn R@5 85.7, context 78.6;
NoMem on the same harness: 89.3 and 85.7.

## build_context retune (2026-11-30)

`build_context` used only the top 5 matches, so on LoCoMo it trailed its own
packed search. Now `retrieval_top_k=30`, `archival_max_ratio=0.9`, and
retrieved memories are dated with the full month name. `run_all.py
--embedder model2vec`, before -> after:

| | LoCoMo ctx | multi-hop | temporal | open-dom | single-hop | LME (100 q) ctx | build p50 LoCoMo | build p50 LME | invariants |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| before | 63.4 | 31.0 | 67.7 | 32.1 | 75.9 | 77.7 | 3.8 ms | 5.1 ms | 500/500 |
| after | **76.2** | **53.0** | **81.1** | **42.8** | **85.7** | **82.6** | 8.7 ms | 12.2 ms | 500/500 |

Keyword only (no embedder), after: LoCoMo ctx 73.5, LME ctx 77.2. Search
R@k is unchanged. Answer accuracy (gpt-4o-mini, 1,000 tokens): LoCoMo J
62.5 -> 70.7 (packed search 72.1), LongMemEval 70.0 -> 74.2 (packed 76.0).

All 470 LongMemEval questions after the retune (`run_all.py
--longmemeval-limit 0`): context recall 83.8 with Model2Vec (76.5 before),
78.2 rules only (70.3 before). Turn R@5 79.3 / 72.9, session R@5 93.3 / 89.7.
Query p50 at 50k messages is 9 ms with Model2Vec, 3 ms rules only.

## Neighbour-aware indexing (step 14, 2026-12-05)

Why: sorting the 403 wrong LoCoMo answers of the 73.8 run by cause, 155
need an evidence turn that is not in the top 100 at all. 179 of those 237
missing turns share no word with the question (after stemming), and 121 of
them share one with the turn before or after: short replies such as "Thanks,
Maria! Three times a week; it keeps us on track." answering "How often do you
work out with your family?".

What: each turn's neighbours' words go in `near_fts`, a new `near` ranker
(BM25 scaled by the best direct keyword hit, weight 0.95), and each vector is
`own + 0.5 * neighbours` (both normalised). Only short exchanges link: a turn
and its neighbour must each be at most 400 characters.

Tuned on LoCoMo conversations 0-4, checked on 5-9 (packed `search`, 1,000
tokens; "net" = wrong answers whose evidence now fits minus right answers
whose evidence no longer does):

| Variant | Evidence in context (tune / held-out) | Net (tune / held-out) |
| --- | --- | --- |
| main | 79.8 / 77.7 | 0 / 0 |
| `near` only, weight 1.5, own-best scaling | 82.9 / 79.5 | +21 / +9 |
| `near` only, weight 0.95, direct-hit scaling | 82.0 / 80.0 | +12 / +9 |
| neighbour-mixed vectors only | 81.1 / 80.4 | +8 / +20 |
| both, before the length limit | 83.0 / 80.6 | +19 / +15 |
| both, short exchanges only (shipped) | 83.1 / 80.2 | +19 / +13 |

Weight 1.5 found more but put a reply above the turn that says the
question's words (a test caught it); 0.95 with direct-hit scaling keeps the
direct match first. Mixing previous-turn text only into vectors (no next
turn) gave +16 / +5.

`run_all.py --embedder model2vec --longmemeval-limit 0`, main -> this step:

| | LoCoMo ctx | multi-hop | temporal | open-dom | single-hop | LME 470 ctx | LME turn R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main | 77.1 | 52.8 | 83.1 | 42.8 | 86.5 | 83.6 | 79.3 |
| no length limit | 80.5 | 51.9 | 85.8 | 45.5 | 91.7 | 81.2 | 76.7 |
| short exchanges only | **80.3** | 51.4 | **85.4** | **45.5** | **91.6** | **83.6** | **79.4** |

Without the limit, LongMemEval lost 2.4 points: a user turn mixed with a
1,600-character assistant answer (and the answer with the question) blurred
both. LoCoMo multi-hop context recall dips 1.4; its R@10 is about flat.

Cost: LoCoMo add p50 0.69 -> 1.68 ms (the previous turn is re-embedded),
search p50 3.6 -> 5.9 ms. `scale_bench.py` at 100k messages: ingest 103 ->
110 msg/s, search p50 50 -> 47 ms, build_context p50 77 -> 68 ms (exact
vectors; noise between runs), disk 595 -> 598 MB, RSS unchanged. Updated-facts
benchmark and LoCoMo conflict flags unchanged; invariants 500/500.

## Photo captions (2026-12-05)

LoCoMo turns that share a photo carry a BLIP description of it
(`blip_caption`), and 61 questions have answer words that appear only there
("What did Melanie paint?" -> the caption "a painting of a sunset"). Our
harnesses dropped it. `add(..., caption=)` now stores it as `[attached: ...]`
after the text. LoCoMo, Model2Vec, 1,000 tokens, captions off -> on:

| | R@5 | ctx | multi-hop ctx | open-dom ctx | full answer in context | caption-only answers in context |
| --- | --- | --- | --- | --- | --- | --- |
| off | 63.8 | 77.1 | 52.8 | 42.8 | 905 / 1,539 | 8 / 61 |
| on | 63.2 | 76.8 | 50.6 | 45.1 | **923 / 1,539** | **33 / 61** |

"Full answer in context" = every content word of the gold answer appears in
the `build_context` text (53 questions gained, 35 lost). Evidence-turn
recall dips slightly because captioned turns are longer and add words to
match; the reader, though, can now see answers that were only in photos.
Rules only: ctx 73.9 -> 73.3, full answers 862 -> 875. LongMemEval has no
attachments, so it is unchanged.

## Optional cross-encoder reranker (2026-12-05)

The failure analysis found 78 LoCoMo questions whose evidence was in the top
100 but ranked 20 or lower, too deep to fit 1,000 tokens. Reranking only the
top 20 changed nothing (they already fit), so `CrossEncoderReranker` rescores
the top 50 with MiniLM-L6 (int8 ONNX) and blends ranks with reciprocal rank
fusion (k=60). Optional extra, off by default. Model2Vec, 1,000 tokens, 4 cores:

| | LoCoMo R@5 | LoCoMo ctx | multi-hop | temporal | open-dom | single-hop | LoCoMo query p50 | LME ctx (470) | LME turn R@5 | LME query p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off | 63.8 | 77.1 | 52.8 | 83.1 | 42.8 | 86.5 | 7 ms | 83.6 | 79.3 | 9 ms |
| on, depth 50 | **68.2** | **80.5** | **56.1** | **86.5** | **46.2** | **90.0** | 196 ms | **85.9** | **81.6** | 805 ms |

The AVX2 int8 build gives the same scores at about twice the time (383 ms on
LoCoMo); AVX-512 VNNI is picked when the CPU has it.

## Latest-mention labels, opt-in (2026-12-06)

LongMemEval knowledge-update failures had all the evidence in context 15 of
19 times; the reader picked the older value ("the first mention is
consistent"). Test: the saved packed-search contexts (LoCoMo after the
tense-aware dates, LongMemEval baseline) were rewritten oldest to newest,
with `(latest mention of this)` / `(earlier mention; a later one exists)` on
lines that share 2-3 of the question's topic words across different days,
then answered and judged by gpt-4o-mini (Batch API, about $0.36):

| | before | after | gained / lost |
| --- | --- | --- | --- |
| LME knowledge-update (78) | 75.6 | **84.6** | 10 / 3 |
| LME multi-session (133) | 66.2 | 63.2 | 3 / 7 |
| LME temporal (133) | 74.4 | 72.9 | 5 / 7 |
| LME all (500) | 76.0 | 76.8 | 24 / 20 |
| LoCoMo open-domain (96) | 46.9 | 42.7 | 5 / 9 |
| LoCoMo multi-hop (282) | 58.9 | 57.8 | 13 / 16 |
| LoCoMo single-hop (841) | 81.3 | 81.8 | 32 / 28 |
| LoCoMo all (1,540) | 74.2 | 73.8 | 59 / 64 |

Paired 95% CIs of the overall change: LoCoMo -1.8 to +1.0, LME -1.8 to
+3.6. Shipped as `NoMem(update_labels=True)`, off by default; the headline
numbers do not use it.

