# Retrieval and vectors

## Searching directly

`build_context()` uses retrieval for you, but you can search on its own:

```python
mem.search("where did I live before?")        # list[Message], best first
for hit in mem.search_hits("where did I live before?", k=3):
    print(round(hit.score, 4), hit.reasons, hit.message.content)
```

```text
0.0273 ['keyword#1', 'slot#2', 'context#2'] I live in Pune.
0.0145 ['slot#1', 'context#1'] I moved to Bangalore last week!
```

`reasons` names every ranker that proposed the message and its rank there.

## Budget-aware context retrieval

By default, `build_context()` considers up to 30 hits. With
`NoMem(retrieval_top_k="auto")`, it considers up to 30, 50, or 100 depending on
the current total context budget. Deeper retrieval gives the packer more
choices without increasing the token cap, but can cost extra latency.
See [Configuration](configuration.md#budget-aware-retrieval-depth-opt-in)
for the exact tiers. Direct search still uses its own `k`, independently
of context retrieval.

## Cost-aware packing

Use `NoMem(packing_strategy="cost")` to favor relatively short, relevant
archival hits without changing direct search results. It discounts a hit's
score by the fourth root of its estimated rendered token cost (with a floor
of 10), then uses the existing two-pass, exact-budget packer, preserving
search/display order and the rules for stretching into the recent window.
This can help histories with long assistant messages but may displace
important long evidence. It is opt-in; configured rerankers fall back to
rank packing. See [Configuration](configuration.md#cost-aware-archival-packing-opt-in).

## Text normalisation

Messages are stored and shown exactly as written. What keyword search
indexes, and what duplicate detection hashes, is a normalised copy
(`nomem.textnorm`, standard library only):

- NFKC: fullwidth `ＬａｓｔＰａｓｓ` is `LastPass`, `ﬁ` is `fi`, and the NFC and
  NFD spellings of `Málaga` are the same word.
- Case folding: `Straße` matches `strasse`; FTS5 also drops accents, so
  `Malaga` finds `Málaga`.
- Zero-width characters and bidi controls are removed, so `Berl\u200bin`
  is `Berlin`.
- Words keep their combining marks: Hindi `क्रिकेट` is one word, not four
  fragments.
- Scripts written without spaces (Chinese, Japanese, Thai, Lao, Khmer,
  Myanmar) are indexed as overlapping character pairs.
- Inside a word that mixes Latin with Cyrillic or Greek look-alikes, those
  letters are mapped to Latin: `PаyPal` with a Cyrillic `а` is found by, and
  extracted as, `paypal`.

`add()` flags the last two cases in `metadata["text_flags"]`
(`"hidden-chars"`, `"mixed-script"`), since both are ways to make text read
differently to a person than to a program. All of this is a no-op on ASCII
text. A store written by an earlier version rebuilds its keyword tables once
when opened (a few seconds per 100,000 messages).

## How ranking works

Each ranker returns up to `pool` (100) candidates, and the fusion sums what
each ranker gives a candidate (`fusion="score"`, the default):

- **keyword**: `weight * (bm25 / best bm25) ** 2`. BM25 has no fixed scale, so
  it is taken relative to the query's best keyword hit, and squared so a hit
  far behind the best one counts for little.
- **near**: BM25 over the words of each turn's neighbours (the turn just
  before and just after it, in the same session; only short exchanges link,
  each turn at most 400 characters), taken relative to the
  best *direct* keyword hit and squared, at weight 0.95. A short reply
  ("Three times a week; it keeps us on track.") shares no word with a
  question about it; the question's words are in the turn it answers. With a
  weight under 1, a turn found only this way stays below a turn that says the
  words itself.
- **vector**: `weight * cosine`. Cosine already has a fixed scale, so a weak
  semantic match stays weak even when it is the best one. Each stored vector
  is the turn's own embedding plus half the embedding of its neighbours'
  text (both normalised first), for the same reason as `near`; the turn
  before is re-embedded when a new one arrives (`Embedder.neighbour_weight`,
  0 turns it off).
- **entity, time, slot**: these only rank, so they add
  `weight * (rrf_k + 1) / (rrf_k + rank + 1)`, worth `weight` at rank 1.

Rank-only fusion (`fusion="rrf"`, NoMem 0.3's default) treats the keyword #1
and #20 as nearly equal and let long turns that repeat a query word outvote a
short turn that is semantically right; score fusion took LongMemEval turn
recall@5 from 57.1% to 78.7% with Model2Vec (see [Benchmarks](benchmarks.md)).

Then:

- an **importance prior** multiplies the score by
  `1 - w/2 + w * importance` (`importance_weight`, default 0.3), where
  importance comes from rules such as numbers, names, dates and first-person
  statements;
- an optional **recency prior** (`recency_half_life_days`, off by default)
  favours newer memories;
- a **long-turn penalty** scales hits over 400 characters by
  `(400 / length) ** 0.3`: a pasted document or a 3,000-character answer
  matches many query words by size alone;
- an **assistant cue**: when the question asks about something the assistant
  said ("the restaurant you recommended", "in our previous conversation"),
  assistant turns' scores are multiplied by 1.6 (`assistant_cue_boost`), and
  the reply next to a matching user turn gets the context lift even though
  its role differs. Such answers sit in the assistant's reply, often a long
  one, while the user's question shares more of the query's words. The cue
  is a regex on past-tense verbs after "you" and on "our last/previous
  conversation"; "remind me" or "we talked about" alone don't fire it, since
  they also ask for the user's own facts;
- a **"when" cue**: when the question asks for a time ("When did ...",
  "What year ...", "How long ago ..."), turns that name a time ("yesterday",
  "last Friday", "in 2019"; see [Dates](concepts.md#dates)) have their scores
  multiplied by 2 (`when_time_boost`). The answer to a "when" question is
  usually the turn that says when, not the one that repeats the question's
  words most;
- a **named-time cue**: when the question names a time but doesn't ask for
  one ("What did Sam do on 4 December 2023?", "Which hobby did Dave pick up
  in October 2023?"), turns said in that time, or naming it, have their
  scores multiplied by 1.5 (`time_match_boost`);
- **near-duplicates** (SimHash within 3 bits) are collapsed to one;
- the **context** ranker adds the turns either side of the top 5 hits, so an
  answer that spans two turns comes in whole. Only neighbours said in the
  same role get it (two people talking; an assistant's reply to a user's
  fact is usually advice about it, not more facts).

Search is scoped to the session: facts are per user, but the slot ranker
only points at messages in the session being searched.

If the embedder raises, `add()` stores the message without a vector and
search falls back to the other rankers (both warn). Vectors of a different
size (from an earlier embedder) are skipped with a warning.

```python
from nomem import NoMem, RetrievalConfig

mem = NoMem(retrieval=RetrievalConfig(
    weights={"keyword": 1.0, "near": 0.95, "entity": 0.5, "time": 0.5,
             "vector": 1.0, "context": 0.35, "slot": 0.5},
    recency_half_life_days=30,   # favour the last month
))
```

The defaults are what the benchmarks back; see
[Benchmarks](benchmarks.md) and `benchmarks/TRAJECTORY.md` for every
ablation behind them.

## Optional vectors

The core is model-free. For semantic matching, pass an embedder (an
embedding model, never a generative one):

```python
from nomem import NoMem, Model2VecEmbedder

mem = NoMem(embedder=Model2VecEmbedder())   # minishlab/potion-base-8M
```

`Model2VecEmbedder` (`pip install nomem-ai[embed]`) is the recommended
default: about 8M parameters, CPU only, about 30 MB, fast enough to embed
every message on write (about 0.4 ms each). It downloads once from the
Hugging Face Hub; pass a local path to run fully offline.

On LoCoMo it lifts search recall@5 from 59.6% to 62.3%, and on LongMemEval
(100-question spread) turn recall@5 from 72.0% to 78.7%.

Its cosine is added to the keyword score at weight 1.0. Under the old
rank-only fusion it had to stay a light tie-breaker (0.15), because a
static embedding's ranking alone is weaker than BM25's; with scores, a weak
cosine stays small and only a strong one moves a result.

| Embedder | Needs | Use it for |
| --- | --- | --- |
| `Model2VecEmbedder(model=...)` | `model2vec` | The default vector ranker. |
| `SentenceTransformerEmbedder(model="BAAI/bge-small-en-v1.5")` | `sentence-transformers` | A stronger encoder (63.9% LoCoMo recall@5). |
| `HashingEmbedder()` | nothing | Character n-grams, no model. Offline use and tests. |
| your own `Embedder` subclass | | Implement `encode(texts) -> list[list[float]]`. |

```python
from nomem import Embedder

class MyEmbedder(Embedder):
    def encode(self, texts):
        return my_model.embed(texts)   # list of float vectors
```

Vectors are stored in the same SQLite file, next to the messages, and held
in memory as one float32 matrix per scope. Search is an exact scan up to
200,000 vectors and an approximate IVF index above that; see
[Scaling](scaling.md) for the numbers and `IndexConfig` to tune it.

## Optional reranker

Search's first pass judges each message on its own words. A cross-encoder
reads the question and a message together and scores how well the message
answers it, which finds replies like "Three times a week" for "How often does
Mel run?". It is too slow for every message, so it only reorders the first
pass's top 50, and its order is blended with the first pass's (reciprocal
rank fusion), so one bad score can't throw away a strong match. It is a small
classifier (22M parameters), not a generative model.

```python
from nomem import NoMem, Model2VecEmbedder
from nomem.rerank import CrossEncoderReranker

mem = NoMem(embedder=Model2VecEmbedder(), reranker=CrossEncoderReranker())
```

`pip install "nomem-ai[rerank]"` adds ONNX Runtime and tokenizers. The
default model is `cross-encoder/ms-marco-MiniLM-L6-v2` in int8 (about 23 MB,
downloaded once; pass a local folder to run offline), and the build for your
CPU is picked automatically. `nomem serve --rerank` and `nomem mcp --rerank`
turn it on for the server. If the model fails, search returns the first
pass's order with a warning.

| `CrossEncoderReranker(...)` | Default | What it does |
| --- | --- | --- |
| `model` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Hugging Face id or local folder with `tokenizer.json` and the ONNX file. |
| `depth` | `50` | First-pass matches to rescore. Cost grows with it. |
| `onnx_file` | for this CPU | ONNX file inside `model`. |
| `max_length` | `256` | Tokens per question and message pair. |
| `threads` | ONNX default | CPU threads. |
| `rrf_k` | `60` | Blending constant. |

LoCoMo (Model2Vec, 1,000 tokens, 4 CPU cores):

| | R@5 | context recall | multi-hop | temporal | open-domain | single-hop | query p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| without | 63.8 | 77.1 | 52.8 | 83.1 | 42.8 | 86.5 | 7 ms |
| with (`depth=50`) | **68.2** | **80.5** | **56.1** | **86.5** | **46.2** | **90.0** | 196 ms |

LongMemEval (all 470 questions, Model2Vec, 1,000 tokens): context recall
83.6 -> **85.9**, turn R@5 79.3 -> **81.6**, session R@5 93.3 -> **95.8**.
Its turns are longer (many assistant answers), so a query costs more there:
about 800 ms at `depth=50`. Lower `depth` to trade recall for speed.

It is off by default: NoMem's own search stays a few milliseconds and needs
no model. Turn it on when a fifth of a second per query is fine, which is
usually the case next to an LLM call.
