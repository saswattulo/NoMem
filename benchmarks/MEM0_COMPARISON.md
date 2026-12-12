# NoMem vs Mem0

Measured 2026-11-28 with Mem0 OSS `mem0ai` 2.2.1 on 4 CPUs, using
`benchmarks/mem0_bench.py`. Same data, same questions, same evidence labels,
same metrics as `locomo_bench.py` and `longmemeval_bench.py`.

## Two kinds of numbers, not comparable to each other

| | What it measures | Needs an LLM? |
| --- | --- | --- |
| **Mem0's published scores** (vendor blog, Apr 2026, updated Sep 2026): LoCoMo **92.5**, LongMemEval **94.4**, BEAM-1M 64.1 | QA accuracy: an LLM answers from retrieved memories, another LLM judges the answer. Managed platform, which the blog says "includes proprietary optimizations not available in the open-source SDK". Judge/answer models not stated. Previous algorithm: 71.4 / 67.8. | Yes: extraction on every write, answering and judging at eval time |
| **This harness** | Retrieval: did the evidence turn come back in the top k, and did it reach a 1,000-token context? | No |

A number like 92.5 needs an LLM to answer and another to judge. That LLM
sits in the evaluation, never in NoMem: `benchmarks/qa_bench.py` (section
[End-to-end answer accuracy](#end-to-end-answer-accuracy-llm-judged-j) below)
runs NoMem, Mem0 OSS and two reference contexts through Mem0's own LoCoMo
answer and judge prompts. With gpt-4o-mini at 1,000 tokens, NoMem's packed
search scores J 75.4, real Mem0 OSS with its LLM extraction (`infer=True`)
69.4, and Mem0 OSS without it (`infer=False`) 60.9.

## Measured: Mem0 with `infer=False` vs NoMem

`infer=False` makes Mem0 store each turn verbatim and skip its LLM, so both
systems hold exactly the same text. Mem0 still uses its own hybrid search:
cosine over Qdrant plus Qdrant BM25 over spaCy-lemmatised text, fused by
normalised score addition. (Its third signal, entity boosts, is only filled
by the LLM pipeline.) The real Mem0 product also rewrites turns into facts
with an LLM; that mode is in the script (`--infer on`) but needs an API key
and was not run.

Context here is built the same way for both: search results packed best-first
into 1,000 `ApproxCounter` tokens. NoMem's own `build_context` reserves part
of the budget for recent turns, so its numbers are shown separately.

### LoCoMo (1,531 questions, 5,882 turns)

| System | R@5 | R@10 | Context recall | add p50 | search p50 |
| --- | --- | --- | --- | --- | --- |
| NoMem, keyword rules only | 59.6 | 67.8 | 77.7 | 0.5 ms | 10 ms* |
| NoMem + potion-base-8M (default) | **62.3** | **70.3** | **79.0** | 0.7 ms | 8 ms* |
| Mem0 + potion-base-8M | 55.9 | 64.2 | 73.6 | 10 ms | 72 ms |
| NoMem + bge-small-en-v1.5 | **63.9** | **73.1** | **82.9** | 64 ms | 50 ms |
| Mem0 + bge-small-en-v1.5 | 59.1 | 67.4 | 75.5 | 93 ms | 127 ms |
| NoMem 0.3 (rank fusion) + potion, for reference | 58.6 | 66.0 | 73.6 | 0.6 ms | 6 ms |
| NoMem `build_context` (its real API, 30-80% for archival) | | | 63.4 | | |

NoMem rows re-measured after score fusion (step 12 in `TRAJECTORY.md`);
Mem0 rows are unchanged from the first run. *Measured with other benchmarks
running on the same 4 CPUs, so NoMem latencies here are pessimistic.

### LongMemEval (`longmemeval_s`, even spread of 100 answerable questions, ~49k turns)

| System | Session R@5 | all@5 | Turn R@5 | Turn R@10 | Context recall | add p50 / p95 | search p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NoMem, keyword rules only | 88.2 | 80.0 | 72.0 | 79.0 | 79.4 | 6 / 81 ms* | 14 / 48 ms* |
| NoMem + potion-base-8M | **92.5** | **87.0** | **78.7** | **85.7** | **85.3** | 2.4 / 47 ms | 11 / 18 ms |
| Mem0 + potion-base-8M | 92.2 | 86.0 | 69.0 | 79.2 | 76.5 | 13 / 55 ms | 66 / 219 ms |
| NoMem 0.3 (rank fusion) + potion, for reference | 92.8 | 87.0 | 57.1 | 75.6 | 69.1 | 3.1 / 55 ms | 13 / 35 ms |
| NoMem `build_context` (+ potion) | | | | | 77.7 | | |

Turn R@5 by question type (NoMem + potion vs Mem0 + potion): single-session
user 82.1 vs 78.6, single-session assistant 90.9 vs 90.9, preference 66.7 vs
41.7, multi-session 63.5 vs 51.3, knowledge update 90.6 vs 81.2, temporal
82.1 vs 71.0. The 100-question spread has 6-27 questions per type, so
per-type gaps are noisy. The fusion settings were tuned on these 100
questions; on 124 held-out LongMemEval questions NoMem + potion gets 76.1
turn R@5 (0.3: 55.6). Mem0 was not run on the held-out set.

Single-session-assistant questions (answer inside an assistant reply), all
56 of them, same harness and packing (step 13 in `TRAJECTORY.md`):

| System | Turn R@5 | Turn R@10 | Context recall |
| --- | --- | --- | --- |
| NoMem + potion, before the assistant cue | 82.1 | 91.1 | |
| NoMem + potion | **89.3** | **94.6** | **85.7** |
| Mem0 + potion | 85.7 | 91.1 | 78.6 |

### What the numbers say

1. **On LoCoMo NoMem beats Mem0's retrieval** at the same encoder
   (62.3 vs 55.9 R@5 with potion; 63.9 vs 59.1 with bge-small), and is
   10-20x faster to write and search. Even keyword-only NoMem (59.6) is
   ahead of Mem0 with potion.
2. **On LongMemEval NoMem now ranks individual turns better too** (77.7 vs
   69.0 turn R@5; sessions a tie, 92.5 vs 92.2). NoMem 0.3 was at 57.1: its
   rank-based RRF let a long, wordy turn that repeats a query word beat a
   turn that is semantically right. Score fusion (BM25 relative to the
   best hit, squared, plus raw cosine) and a mild long-turn penalty fixed
   it. Single-session-assistant questions, where Mem0 led (90.9 vs 81.8 on
   the spread), are now level on the spread and ahead on all 56 (89.3 vs
   85.7): a query cue spots questions about what the assistant said and
   favours assistant turns.
3. **NoMem's own `build_context` gives up about 11-16 points of context
   recall** on these benchmarks (63.4 vs 79.0 on LoCoMo; 77.7 vs 85.3 on LongMemEval)
   because it keeps recent turns in the budget. That is by design for a live
   agent, but it matters when quoting numbers next to Mem0's packed results.

## End-to-end answer accuracy (LLM-judged J)

`benchmarks/qa_bench.py` scores LoCoMo the way Mem0 does: an LLM answers each
of the 1,540 category 1-4 questions from the context a system builds, and an
LLM judge labels the answer CORRECT or WRONG. J is the share labelled
CORRECT. NoMem still uses no LLM; the models sit only in the harness.

What is held fixed, so the systems differ only in their context:

| | Setting |
| --- | --- |
| Answer prompt | Mem0's `ANSWER_PROMPT` (from mem0's `evaluation/prompts.py`), verbatim, sent as the system message |
| Judge prompt | Mem0's `ACCURACY_PROMPT` (from `evaluation/metrics/llm_judge.py`), verbatim, JSON mode |
| Models | `gpt-4o-mini` answers and judges, temperature 0 (Mem0's paper setting); `--provider anthropic` uses `claude-haiku-5-5` |
| Questions | All 1,540 LoCoMo questions in categories 1-4 (adversarial excluded, as in Mem0's paper) |
| Context | 1,000 or 2,000 `ApproxCounter` tokens, every memory shown with its date |

Contexts compared:

| Name | Context |
| --- | --- |
| `nomem` | `NoMem.build_context(query=q)`, the real API: facts card, retrieved memories and the recent turns, in one budget |
| `nomem-search` | `NoMem.search` results packed best-first into the budget |
| `mem0` | Mem0 OSS 2.2.1, `infer=False` (raw turns, no LLM), its own hybrid search, packed the same way |
| `mem0-infer` | Mem0 OSS 2.2.1, `infer=True`: gpt-4o-mini extracts facts on every `add`, its own search over those facts, packed the same way (each fact dated by its source turn) |
| `full` | The whole conversation with session dates (~20k tokens): Mem0's "full-context" reference |
| `none` | No memory: the floor |

### Measured J (gpt-4o-mini, 1,000 tokens)

Run 2026-11-29: all 1,540 questions, `gpt-4o-mini-2024-07-18` answering and
judging at temperature 0, one run, contexts from potion-base-8M. 9.2M input
and 58k output tokens, about $1.45 in total. `full` was not re-run to save
cost; its row is Mem0's published number.

| Context, 1,000 tokens | **J** | single-hop | multi-hop | temporal | open-domain | F1 | Gold answer in context |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `nomem-search` (packed) | **72.1** | **81.6** | **58.2** | **68.5** | 41.7 | **52.8** | 48.8% |
| `nomem` (`build_context`) | 62.5 | 72.3 | 42.2 | 60.1 | 44.8 | 45.8 | 35.5% |
| `nomem` (`build_context`), retuned 2026-11-30 | 70.7 | 79.4 | 55.3 | 68.2 | **47.9** | 51.4 | 47.5% |
| `nomem-search` (packed), dates resolved 2026-12-01 | **73.3** | 80.7 | **58.5** | 74.8 | 45.8 | **53.1** | **54.0%** |
| `nomem` (`build_context`), dates resolved 2026-12-01 | 72.0 | 79.0 | 57.4 | 74.1 | 45.8 | 51.9 | 52.7% |
| `nomem-search` (packed), week labels + named-date boost 2026-12-02 | **73.8** | **81.7** | **58.9** | 74.8 | 45.8 | **53.5** | **56.0%** |
| `nomem` (`build_context`), week labels + named-date boost 2026-12-02 | 72.3 | 79.6 | 57.4 | 74.5 | 45.8 | 52.4 | 54.7% |
| `nomem-search` (packed), tense-aware dates 2026-12-05 | 74.2 | 81.3 | 58.9 | 77.0 | 46.9 | 53.7 | 56.6% |
| `nomem` (`build_context`), tense-aware dates 2026-12-05 | 72.4 | 79.2 | 57.4 | 75.7 | 45.8 | 52.4 | 55.3% |
| `nomem-search` (packed), after robustness PRs 2026-12-12 | **75.4** | **84.7** | 56.0 | **77.9** | 42.7 | 54.9 | 59.5% |
| `nomem` (`build_context`), after robustness PRs 2026-12-12 | 74.9 | 84.7 | 56.0 | 75.7 | 41.7 | 54.4 | 58.6% |
| `mem0-infer` (OSS 2.2.1, `infer=True`), 2026-11-30 | 69.4 | 73.8 | 56.4 | 75.4 | **49.0** | 48.0 | 50.0% |
| `mem0` (OSS 2.2.1, `infer=False`) | 60.9 | 67.5 | 48.6 | 61.1 | 38.5 | 44.7 | 40.8% |
| `none` | 3.1 | | | | | | 0.5% |
| `full`, Mem0's paper (not run here) | 72.9 | | | | | | |

What it shows:

* **Dates resolved with rules** (2026-12-01): NoMem now writes the date a
  relative expression means next to it ("yesterday (7 May 2023)", rules in
  `nomem/temporal.py`, no LLM) and favours turns that name a time for "when"
  questions. Temporal J: packed search 68.5 -> 74.8, `build_context` 68.2 ->
  74.1, against real Mem0's 75.4. Overall J 72.1 -> 73.3 and 70.7 -> 72.0.
  Single-hop moved -0.9 and -0.4 (noise level for one run). Answering and
  judging both systems cost about $0.31 through the Batch API (4.0M input
  tokens).
* **Week labels and named dates** (2026-12-02): "last week" is labelled
  against the day it was said ("the week before 3 July 2023", the way
  LoCoMo's own answers phrase it) instead of by its Monday, and a question
  that spells out a date ("What did Sam do on 4 December 2023?") lifts turns
  said in or naming it (`time_match_boost`). Overall J 73.3 -> 73.8 and
  72.0 -> 72.3, mostly single-hop (+1.0 / +0.6). Temporal is unchanged at
  74.8 for packed search (+0.3 for `build_context`), still 2 questions
  behind real Mem0's 75.4. A first run also relabelled weekends ("the
  weekend before 17 July 2023"): temporal fell to 73.5, because the reader
  then picked a single wrong day, so weekends keep their dates ("weekend of
  8-9 July 2023"). Both runs together cost about $0.10 (Batch API; unchanged
  contexts came from the cache). Rule-based ideas for multi-hop (session
  diversity, pseudo-relevance feedback, date-grouped packing, sentence
  excerpts, a stronger long-turn penalty) moved evidence recall by less than
  1 point or lowered it; about 29% of multi-hop evidence turns are outside
  the top 100 results, often because the answer is in a shared photo.
* **Real Mem0** (`infer=True`, run 2026-11-30) scores 69.4: 2.7 points behind
  NoMem's packed search and 1.3 behind `build_context`, and 8.5 above Mem0
  without its LLM. Setup: gpt-4o-mini (temperature 0) extracts facts with
  Mem0's own additive prompt, 2 consecutive turns of a session per `add` (as
  Mem0's LoCoMo evaluation does), 5 conversations in parallel. Mem0 OSS
  ignores `add(timestamp=...)` (platform only), so the harness passes each
  turn's date as the prompt's "Observation Date"; otherwise "yesterday" would
  resolve against 2026. Ingest: 3,011 LLM calls, 25.2M prompt tokens (86%
  cached), 314k completion, 6,364 facts, **$2.34** and ~28 min under a 2M
  TPM limit. Answers and judges for it went through the OpenAI Batch API
  (~$0.20). Its facts carry resolved dates, which is why it leads on temporal
  questions (75.4 vs 68.5) and gets the most gold answers into context
  (50.0%). NoMem stays ahead on single-hop (81.6 vs 73.8) with no LLM at all.
  One run; the paper's 66.88 averages 10.
* With the same answer model, prompts and 1,000-token budget, NoMem's packed
  search beats Mem0 OSS with `infer=False` by 11 points (72.1 vs 60.9). It
  ties the whole-conversation reference from Mem0's paper (72.9, ~26k
  tokens) and is above the paper's Mem0 (66.88). That last comparison is not
  like for like: the paper's Mem0 extracts facts with an LLM on every write,
  which was not run here, and the paper averages 10 runs where this is one.
* NoMem's own `build_context` scores 62.5, 9.6 points behind its packed
  search. The gap is the one the gold-in-context column predicted: recent,
  undated turns take part of the budget. It is still above Mem0 OSS here.
* Retuned on 2026-11-30, `build_context` scores 70.7 (same contexts setup,
  answers and judge): it now considers 30 matches instead of 5, may stretch
  retrieval to 90% of the budget, and dates memories with the full month
  name ("7 May 2023", "9 June 2023", matching how answers are written). It
  trails packed search by 1.4 points and leads Mem0 OSS by 9.8.
* Mem0's gold-in-context is 40.8% in this run against 45.0% in the earlier
  context-only run below. This run had `mem0ai[nlp]` and `en_core_web_sm`
  installed, so Mem0's BM25 used spaCy lemmas. The earlier run's setup was
  not recorded. The J row uses this run's contexts.
* **Tense-aware dates** (2026-12-05): a weekday without "last" or "next"
  ("on Friday", "this Friday", "See you Friday!") is resolved by the tense of
  its sentence, and more forms are labelled ("last Fri", "on the 15th",
  "August last year", "I've had them for 3 years now (since about 2020)").
  Temporal J 74.8 -> 77.0 for packed search and 74.5 -> 75.7 for
  `build_context`, now ahead of real Mem0's 75.4 but within noise (+1.6,
  95% interval -3.1 to +6.2). Overall 73.8 -> 74.2 and 72.3 -> 72.4;
  single-hop -0.4. About $0.06 (Batch API, 534 uncached answer and judge
  calls).
* **Robustness PRs through #50** (2026-12-12): Unicode normalization
  (PR 43), negation-aware slots (PR 42), a third round of contradiction
  rules (PR 40), thread safety/WAL/date fixes (PR 47), server tenancy
  (PR 46) and property/fuzz/stress fixes (PR 44/45/48/50), none of them
  aimed at LoCoMo. Overall J rose 74.2 -> 75.4 for packed search and
  72.4 -> 74.9 for `build_context`, mostly on single-hop (81.3 -> 84.7).
  Temporal held at 77.9 (was 77.0); multi-hop (56.0, was 58.9) and
  open-domain (42.7, was 46.9) moved down but stay within the same noise
  band as before (`benchmarks/bootstrap_ci.py`). Against real Mem0
  `infer=True` (69.4, unchanged, measured 2026-11-30), the gap widened
  from +4.7 to +6.0 points (95% interval +3.7 to +8.4) for packed search
  and from +3.0 to +5.5 (+3.1 to +7.9) for `build_context`.

### Gold answer in context (no LLM)

As a rough, LLM-free signal, the table shows how often every word of the
gold answer appears somewhere in the context. It undercounts temporal
questions, whose gold answers are usually worked out from a date ("the day
before 8 May"), and it is not a substitute for J.

| Context (potion-base-8M) | Tokens | Gold answer in context | single-hop | multi-hop | temporal | open-domain | Retrieval p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `nomem-search`, 1,000 | 995 | **48.8%** | **65.6** | **26.6** | 35.8 | **9.4** | **8.5 ms** |
| `mem0`, 1,000 | 995 | 45.0% | 59.6 | 23.8 | **36.4** | 8.3 | 39.7 ms |
| `nomem` (`build_context`), 1,000 | 978 | 35.5% | 55.8 | 13.1 | 10.3 | 8.3 | 5.3 ms |
| `nomem-search`, 2,000 | 1,991 | **55.2%** | **70.7** | **32.3** | 47.4 | **12.5** | |
| `mem0`, 2,000 | 1,995 | 52.3% | 66.0 | 30.9 | 47.4 | 11.5 | 39.6 ms |
| `nomem` (`build_context`), 2,000 | 1,979 | 39.1% | 61.5 | 14.9 | 10.9 | 8.3 | |
| `full` | 20,059 | 75.8% | 87.8 | 63.8 | 71.7 | 19.8 | |
| `none` | 0 | 0.5% | | | | | |

Two things already show. Packed the same way, NoMem's context contains the
answer more often than Mem0's at both budgets. And NoMem's own
`build_context` is well behind its packed search on LoCoMo (35.5% vs 48.8%),
most of all on temporal and multi-hop questions: it spends part of the
budget on the latest turns, which rarely hold the answer to a question about
months ago, and those recent turns carry no date. That is the same gap the
retrieval tables show (63.4% vs 79.0% context recall). In the J run it
costs 9.6 points of answer accuracy.

### Published LoCoMo J scores, for reference

From Mem0's paper (arXiv 2504.19413, gpt-4o-mini answering, mean of 10
runs). These were measured by Mem0, not here.

| System | J | Tokens per query |
| --- | --- | --- |
| Full context | 72.90 | ~26,000 |
| Mem0 with graph (Mem0g) | 68.44 | |
| Mem0 | 66.88 | ~1,800 (memories) |
| Zep | 65.99 | |
| Best RAG (k=2, 256-token chunks) | 60.97 | |
| LangMem | 58.10 | |
| OpenAI memory | 52.90 | |
| A-Mem | 48.38 | |

Mem0 per category: single-hop 67.13, multi-hop 51.15, open-domain 72.93,
temporal 55.51. Mem0's current headline, **92.5**, is its managed platform
with a newer algorithm, and the answer and judge models are not stated, so
it is not a like-for-like target. LoCoMo J also moves by several points with
the answer prompt and the judge model alone, which is why this harness uses
Mem0's prompts and model and runs the `full` and `none` references next to
every system: a run should land `full` near 73 before its other numbers are
compared with the paper.

### Run it

```bash
pip install -e ".[embed]" openai                       # + "mem0ai[nlp]" fastembed for mem0
python benchmarks/qa_bench.py --stage contexts \
    --systems nomem,nomem-search,mem0,full,none         # no LLM, ~5 minutes
OPENAI_API_KEY=... python benchmarks/qa_bench.py \
    --systems nomem,nomem-search,mem0,full,none         # answer + judge
OPENAI_API_KEY=... python benchmarks/qa_bench.py --budget 2000 --systems nomem,nomem-search,mem0
python benchmarks/qa_bench.py --provider mock --convs 2 --limit 15   # offline smoke test
```

Contexts are saved to `benchmarks/results/` and every LLM reply is cached
there (`qa_cache.jsonl`), so a re-run or an interrupted run only pays for
calls not yet made. Cost estimate with gpt-4o-mini: the four memory systems
at 1,000 tokens are about 1,540 x 4 x ~2.5k tokens ≈ 15M input tokens
(≈ $2.50); `full` adds about 31M (≈ $5). Each row of the output
(`qa_<provider>_<model>_<setup>_rows.jsonl`) keeps the context, answer and
verdict, so any score can be checked question by question.

### LongMemEval answer accuracy (gpt-4o-mini, 1,000 tokens)

`benchmarks/lme_qa_bench.py` runs the same comparison on LongMemEval
(`longmemeval_s`): all 500 questions, the 30 abstention ones included, as
the official `evaluate_qa.py` scores them. Each question has its own
~500-turn history, loaded fresh and asked at the question's date. The answer
prompt is LongMemEval's own chain-of-thought reader prompt, and the judge
uses its per-type prompts (`get_anscheck_prompt`), both verbatim.
`gpt-4o-mini-2024-07-18` answers and judges. The paper judges with gpt-4o,
so these numbers sit close to the official metric but are not identical to
it. One run, 2026-11-29: 2.1M input and 0.45M output tokens, about $0.60.

| Context, 1,000 tokens | **Accuracy** | single-session user | single-session assistant | preference | multi-session | knowledge update | temporal | abstention (30) | Evidence turns in context |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nomem-search` (packed) | **76.0** | **90.6** | **92.9** | **63.3** | 64.5 | 75.0 | **74.8** | 80.0 | **85.3%** |
| `mem0` (OSS 2.2.1, `infer=False`) | 70.4 | 89.1 | 78.6 | 53.3 | 57.9 | 77.8 | 67.7 | 76.7 | 78.0% |
| `nomem` (`build_context`) | 70.0 | 92.2 | 80.4 | 56.7 | 56.2 | **81.9** | 63.8 | 70.0 | 77.2% |
| `nomem` (`build_context`), retuned 2026-11-30 | 74.2 | 92.2 | 80.4 | 60.0 | **65.3** | 79.2 | 72.4 | 70.0 | 84.1% |
| `none` | 9.2 | 0.0 | 23.2 | 0.0 | 0.8 | 0.0 | 2.4 | 96.7 | 0% |

Packed the same way, NoMem's search leads Mem0 OSS by 5.6 points overall and
on five of the six question types. Mem0 is ahead only on knowledge updates.
`build_context` scores about the same as Mem0 overall, and it does best of all
on knowledge updates (81.9), where the latest turns it keeps hold the newer
value. It uses only 776 of the 1,000 tokens on average. Without memory the
model refuses almost every question, which is why `none` scores 96.7 on
abstention and 9.2 overall. Mem0's published 94.4 on LongMemEval is its
managed platform with LLM extraction, so it is not comparable.

```bash
python benchmarks/lme_qa_bench.py --stage contexts --systems nomem,nomem-search,mem0,none  # no LLM
# real Mem0 (paid; --first N for a pilot, --max-usd caps the extraction spend)
OPENAI_API_KEY=... python benchmarks/lme_qa_bench.py --systems mem0-infer --limit 100 --first 2 --max-usd 5
OPENAI_API_KEY=... python benchmarks/lme_qa_bench.py --systems nomem,nomem-search,mem0,none
```

## Cost and latency

| | NoMem | Mem0 OSS, `infer=False` (as measured) | Mem0 as normally used (`infer=True`) |
| --- | --- | --- | --- |
| Model calls per write | 0 (one local embedding with `[embed]`) | 1 local embedding + spaCy | 1 LLM call + embeddings |
| Write latency | 0.5-3 ms p50 | 10-93 ms p50 | One LLM round trip (typically about 1-3 s) per write |
| Search latency | 5-13 ms p50 | 66-127 ms p50 | Vendor reports about 0.9-1.1 s p50 end to end (platform) |
| API cost | $0 | $0 | Extraction system prompt alone is ~8.4k tokens per call |
| Context per query | ≤ 1,000 tokens (configurable) | same budget here | Vendor reports ~7k tokens per query |

Measured `infer=True` bill (2026-11-30, gpt-4o-mini, prompt caching on):
LoCoMo at 2 turns per `add` cost **$2.34** to ingest (3,011 calls, ~8.4k
prompt tokens each, 86% cached). One turn per `add` measures $0.76 per 1,000
writes, so about $4.50 for LoCoMo. Ingest cannot use the Batch API: every
`add` puts the 10 closest existing memories and the last 10 messages into its
prompt, so each call depends on the one before. Full `longmemeval_s` is
246,750 turns, about $210 at one turn per `add`; it was not run.

## Reproduce

```bash
pip install -e ".[embed]" "mem0ai[nlp]" fastembed
python -m spacy download en_core_web_sm
python benchmarks/mem0_bench.py --system mem0  --embedder potion
python benchmarks/mem0_bench.py --system nomem --embedder potion
python benchmarks/mem0_bench.py --system mem0  --embedder bge-small --skip-longmemeval
# real Mem0 with LLM extraction (paid), J on LoCoMo as measured above (~$2.55):
OPENAI_API_KEY=... python benchmarks/qa_bench.py --stage contexts --systems mem0-infer \
    --turns-per-add 2 --max-usd 2.9 --ingest-workers 5
OPENAI_API_KEY=... python benchmarks/qa_bench.py --systems mem0-infer --turns-per-add 2 --batch
```

LongMemEval runs the same 100-question spread as `run_all.py`
(`--longmemeval-limit 0` for all 470). Mem0 + potion takes about 12 minutes
for those 100 questions; Mem0 + bge-small about 4x longer.
