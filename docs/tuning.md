# Choosing hyperparameters

Tune NoMem for the context your application actually needs. The largest
token budget, deepest retrieval, and all optional policies enabled together
are not necessarily the best combination. Start with a profile, measure
evidence recall, answer quality, latency, and recent-context retention,
then change one setting at a time.

## 1. Pick a memory budget

`max_tokens` budgets the assembled memory context, not the entire model
request. Subtract the space needed for external system prompts, the current
query, tool definitions/results, message framing, the reserved answer, and
a safety margin from your model's context window. Use only the remaining
space for NoMem (or less, to control cost and latency).

Start at 1,000 tokens for a tight budget, compare 2,000 for a middle ground,
and try 4,000 for recall-heavy tasks. The default is 3,000. Always keep the
fixed `core` small enough to fit: NoMem includes it even if it alone exceeds
the budget and logs that condition. Use a counter suited to your model
(e.g. `OpenAICounter(model=...)` with the `openai` extra for OpenAI models)
and verify actual provider input-token usage; an approximate counter is
not a guarantee about the provider's context limit.

## 2. Choose retrieval depth and packing

| Setting | Start with | When to change it |
| --- | --- | --- |
| `retrieval_top_k` | `30` or `"auto"` | Try auto for more candidates at larger budgets. Keep fixed K for a tighter latency budget; use 0 for no archival retrieval. |
| `archival_ratio` | `0.3` | Try `"auto"` for queries requiring several short, older memories. |
| `archival_max_ratio` | `0.9` | Lower this (e.g. 0.6) when recent conversational continuity matters more. |
| `packing_strategy` | `"rank"` | Compare `"cost"` on histories with long or highly variable turn lengths. |
| `facts_ratio`, `summary_ratio` | `0.1`, `0.0` | Allocate more only if current facts or extractive summaries improve the measured task. Both compete for the same budget. |
| `embedder` | `None` | Add `Model2VecEmbedder()` for semantic matching. Benchmark rules-only and hybrid separately. |

With `retrieval_top_k="auto"`, the total memory budget determines the
candidate limit:

| `max_tokens` | Top-K |
| ---: | ---: |
| 1,000 or less | 30 |
| 1,001–2,000 | 50 |
| Above 2,000 | 100 |

K is the number of ranked candidates considered, not the number of memories
guaranteed to fit. The ranker's candidate pool (default 100 per ranker) and
the content budget still apply. Direct `search()` has its own independent K.

The archival ratios apply to the available budget **after** core, facts
and summary allocations. The usual initial slice is 30%; unused archival
tokens roll back into recent context, and direct matches can stretch the
slice. Automatic allocation starts at the smaller of 30% and the maximum,
and may increase to as much as 90% (capped by the maximum) when more than
2,000 tokens remain and several top-ranked older direct matches are short.
It is not a blanket 90% reservation. See the exact
[allocation rule](configuration.md#query-aware-archival-allocation-opt-in).

For a fixed numerical slice, set the initial and maximum ratios to the
same value (e.g. `0.3` and `0.3`). Otherwise keep the initial numeric ratio
at or below the maximum; lowering the maximum alone below the initial
numeric ratio does not shrink the initial slice. A smaller archival cap
leaves more room for recent conversation, but actual recent turns must fit
and may be fewer than expected.

Cost-aware packing discounts relevance by rendered token cost. It can fit
more concise evidence at the same budget, but might skip an important long
turn. It does not change search ranking, and an explicitly configured
reranker falls back to rank packing. See
[Configuration](configuration.md#cost-aware-archival-packing-opt-in).

## 3. Start with a workload profile

These are starting points for evaluation, **not new defaults** or
universally optimal settings. Use the budget your application can afford.

| Workload | Budget | Top-K | Archival ratio | Max ratio | Packing |
| --- | ---: | --- | --- | ---: | --- |
| Low-cost or latency-sensitive | 1,000 | 30 | 0.3 | 0.9 | rank |
| Live chat, recent context first | 2,000 | 30 | 0.3 | 0.6 | rank |
| Older facts across many short turns | 4,000 | auto | auto | 0.9 | rank |
| Long assistant replies, support or research histories | 4,000 | auto | 0.3 | 0.9 | cost |

The recent-context-first profile is an illustrative starting point, not a
separately benchmarked configuration. If latency is the principal constraint,
compare fixed K at all candidate budgets.

For a short-turn, recall-heavy workload, for example:

```python
from nomem import NoMem

mem = NoMem(
    max_tokens=4000,
    retrieval_top_k="auto",
    archival_ratio="auto",
    archival_max_ratio=0.9,
    packing_strategy="rank",
)

mem.add_user("I collect antique maps.")
ctx = mem.build_context("What do I collect?")
print(ctx.tokens_used, ctx.max_tokens)
print(ctx.usage())   # retrieved, recent, facts, summary, core and free
print(ctx.explain())  # chosen K, reservation, packing and skipped turns
```

For long-turn histories, try the cost-aware variant:

```python
from nomem import NoMem

mem = NoMem(
    max_tokens=4000,
    retrieval_top_k="auto",
    archival_ratio=0.3,
    archival_max_ratio=0.9,
    packing_strategy="cost",
)
```

Both examples are rules-only and run without any model. To match hybrid
retrieval in the experiment below, install `nomem-ai[embed]`, and pass
`embedder=Model2VecEmbedder()` when constructing either instance (import
`Model2VecEmbedder` from `nomem`). The default is the small local
`minishlab/potion-base-8M` embedding model. Ingest/index the history with
the chosen embedder; changing an existing store's embedder does not
automatically vectorize all previously stored turns.

Python's [MemoryService](server.md#python-memoryservice) accepts the same
three opt-in policy settings in its constructor. Call
`service.context(query, max_tokens=2000, explain=True)` to inspect a
per-request budget and its decisions. Automatic K follows that budget.

## 4. What the benchmark tells us

The [combined-policy experiment (21 Dec 2026)](https://github.com/saswattulo/NoMem/blob/b4bfb8849d2711569cdd2924b7ecf087dfff547d/research/2026-12-21-combined-policies/README.md)
ran 60,030 native context builds across all 1,531 eligible LoCoMo questions
and 470 answerable LongMemEval-S questions, with both rules-only and
hybrid (Model2Vec) retrieval. The table compares the fixed-30 baseline
(numeric archival ratio 0.3, rank packing) with the workload-specific
profiles above, using hybrid retrieval.

| Dataset / policy | 1,000 tokens | 2,000 tokens | 4,000 tokens |
| --- | ---: | ---: | ---: |
| LoCoMo — fixed K30 | 80.39% | 84.11% | 85.48% |
| LoCoMo — auto K + auto allocation, rank | 80.39% | 85.75% | **90.05%** |
| LongMemEval-S — fixed K30 | 83.57% | 89.08% | 92.22% |
| LongMemEval-S — auto K + cost packing, ratio 0.3 | 86.59% | 91.18% | **96.28%** |

For rules-only retrieval at 4,000 tokens, the same short-turn and long-turn
profiles scored 87.79% (LoCoMo) and 89.23% (LongMemEval-S), versus 82.95%
and 86.94% for the respective fixed-K30 baselines.

These percentages are **context evidence recall**: the average fraction of
a question's labelled gold turns whose text reached the assembled context.
They are **not QA accuracy**, nor are they the probability an agent
answers correctly. No generating model or answer judge was used. The
experiment used ApproxCounter, no reranker, default fact/summary settings,
`guard_memories=False`, and a 0.9 maximum archival ratio. Thirty
LongMemEval-S abstention questions were excluded from evidence recall
because they have no answer evidence. See the research report for full
policy comparisons, uncertainty, source versions, and reproduction
instructions, and [Benchmarks](benchmarks.md) for other metrics.

Practical takeaways:

- Deeper retrieval improved recall on short conversations at 4,000 tokens.
  Auto allocation added only 0.24 percentage points over auto K with fixed
  allocation in hybrid LoCoMo, an uncertain improvement.
- On LongMemEval-S, cost-aware packing with auto K reached 96.28%;
  enabling auto allocation too did not improve recall. On hybrid LoCoMo,
  enabling cost packing alongside both automatic policies lowered recall
  from 90.05% to 89.69%.
- More candidates consume CPU: at 4,000 tokens, median native context-build
  latency in the hybrid experiment rose from about 17 to 43 ms for the
  short-turn profile, and from about 16 to 50 ms for the long-turn profile.
  These are controlled concurrent benchmark measurements, not service
  latency guarantees. More retrieved evidence can also displace recent
  turns. Neither trade-off is captured by evidence recall alone.

## 5. Validate on your own workload

1. Build a representative evaluation set of real histories and queries:
   recent follow-ups, old facts, long replies, multi-turn evidence, updates,
   and queries with no answer. Label gold evidence and expected answers.
   Keep a held-out set untouched while choosing parameters.
2. Run the fixed-K30, rank-packing baseline at 1,000, 2,000 and 4,000 tokens
   (or budgets allowed by your model). Repeat with auto K. Hold history,
   embedder, counter, facts, summary, guards, scope and reader fixed.
3. Compare auto allocation and cost packing separately; test both together
   only if useful. Record the resolved K and budget from `ctx.explain()`,
   and inspect `ctx.usage()` and `ctx.messages`. Track how many recent
   turns survive and whether retrieved evidence is relevant.
4. Measure:
    - Candidate recall at the chosen K and context evidence recall
      (including questions with all required evidence). Check by question
      type, not just the overall mean.
    - End-to-end QA accuracy and abstention quality with the same reader,
      prompt and grading criteria for every configuration.
    - Actual prompt tokens, p50/p95 context-build latency, request cost and
      recent-context retention. Check guard and formatting overhead with
      your production settings.
5. Select the smallest budget and simplest policy that meet your recall,
   QA and latency targets. Evaluate once on held-out histories, compare
   per-query wins and regressions, then monitor the same metrics in production.

If recall is low even among candidates, inspect
`mem.search_hits(query, k=...)` and their ranking reasons. Check correct
user/session scope, embedding coverage and candidate depth first. The
direct search list is diagnostic; candidates already in the recent window
may be skipped during archival packing. Only then tune
[ranker weights and priors](configuration.md#retrievalconfig) (such as
`pool`, `length_penalty` or `context_span`). If candidate recall is high
but context recall is low, adjust budget, archival slice or packing
instead. If evidence reaches the context but QA is still poor, inspect
the reader's instructions, reasoning, and use of evidence.

Keep your isolation and prompt-injection protections enabled as appropriate
for your application: `scope="session"` is the default, and `scope="user"`
allows retrieval across sessions of the same user, not across users.
`MemoryService` enables memory guard markup by default. Do not disable
protections to reproduce a benchmark's token counts or improve recall.
