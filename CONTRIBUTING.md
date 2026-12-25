# Contributing to NoMem

Thanks for helping. This page covers the one rule that shapes everything,
how to set up, where the code lives, and what a pull request needs.

## The one rule: no LLM in the pipeline

NoMem never calls a generative model to store, index, summarise or retrieve
memories. Everything it does is a rule, a classic IR/NLP method, or an
optional small embedding model behind a pip extra (`nomem-ai[embed]`) with a
model-free fallback. A change that adds an LLM call inside `nomem/` will not
be merged. LLMs are fine in `benchmarks/`, where they act as reader and judge
of the answers, never as part of NoMem.

## Setup

```bash
git clone https://github.com/saswattulo/NoMem && cd NoMem
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest                      # about 20 seconds, no network, no models
```

The suite includes Hypothesis property tests (the context always fits the
budget, results are deterministic, Unicode forms of a query match, erasure
leaves nothing) and fuzz tests for odd and long text. Slow load tests are
marked `stress` and run nightly in their own workflow; run them locally with
`pytest -m stress`, and `HYPOTHESIS_PROFILE=stress pytest tests/test_properties.py`
for many more random examples. A test that exposes a known, open bug is
marked `xfail` with a link to where it is tracked; remove the mark with the fix.

The core has no dependencies. Extras only matter for the code that uses
them: `pip install -e ".[dev,embed,mcp]"` for vectors and the MCP server, or
one framework's extra (`langgraph`, `crewai` ...) to run its adapter tests.
Tests for an extra that is not installed are skipped.

## Where things live

A message goes in through `NoMem.add()` and comes out through
`NoMem.build_context()` or `NoMem.search()`. The modules, in that order:

| Module | What it does |
| --- | --- |
| `core.py` | `NoMem`, the engine: `add()`, `search()`, `build_context()`, facts, conflicts, `forget()`. |
| `store.py` | SQLite persistence: messages, FTS5 keyword index, annotations, slot facts, conflicts, vectors. |
| `textnorm.py` | Unicode normalisation for indexing and hashing: NFKC, case folding, invisible characters, words of any script, character pairs for unspaced scripts. |
| `annotate.py` | Write-time rules: sentences, entities, dates, keyphrases, slot facts ("I live in Pune"). |
| `temporal.py` | Relative dates ("last Friday") resolved against when a message was said. |
| `conflicts.py` | Contradiction detectors (`slot`, `frame`, `update`) run on every write. |
| `retrieval.py` | Hybrid search: keyword, entity, time, slot and vector rankers, fused and de-duplicated. |
| `embed.py`, `ann.py` | Optional vector ranker (Model2Vec and friends) and its exact/IVF index. |
| `compactor.py` | Optional extractive summary of turns that left the window (quotes only). |
| `tokens.py` | Token counters (tiktoken, Anthropic, or an approximation). |
| `models.py` | `Message`, `LogEntry`, `ContextResult`. |
| `service.py`, `http_api.py`, `mcp_server.py`, `cli.py` | Thread-safe service, HTTP API, MCP server and the `nomem` command. |
| `integrations/` | Framework adapters, all thin wrappers over `_toolkit.MemoryToolkit`. |

The [concepts page](https://saswattulo.github.io/NoMem/concepts/) explains
the memory tiers and the token budget, and
[Design and research](https://saswattulo.github.io/NoMem/research/) explains
why the design is what it is.

## Research notes

Before you (human or agent) start researching or experimenting on an area —
retrieval, conflicts, temporal handling, scaling, and so on — check
[`research/`](research/README.md) first for an existing write-up, so you
don't duplicate work already done. When you produce research output of your
own (a deep-research report, a failure analysis, a benchmark experiment that
didn't ship), drop it there too, following that folder's naming and
frontmatter conventions. It's raw material, not a canonical log — a finding
that leads to a real change still needs the usual `docs/decisions.md` and
`CHANGELOG.md` entries.

## Keeping the code easy to read

CI checks code complexity with [radon](https://radon.readthedocs.io/)
through [xenon](https://github.com/rubik/xenon). Run the same check
locally before you push:

```bash
xenon nomem --max-absolute C --max-modules B --max-average A
radon cc nomem -s -n C      # list the functions rated C or worse
```

No function in `nomem/` may be rated worse than C (cyclomatic complexity
above 20). If yours is, split it into named steps: a helper with a docstring
that says what it decides is easier to read than a comment over a branch.

CI also runs [ruff](https://docs.astral.sh/ruff/) in pyflakes-only mode
(`[tool.ruff.lint] select = ["F"]` in `pyproject.toml`) over everything
except `research/` (frozen experiment snapshots — see above). It only
catches real correctness issues (unused imports/variables, undefined
names), not style; the codebase's compact, one-liner-heavy style is a
deliberate choice, not something to fight with a linter. Run it locally
before you push:

```bash
ruff check .
```

Other conventions:

- Public functions and classes get a docstring that says what they return
  and any surprise in how.
- Keep behaviour changes and refactors in separate pull requests. A refactor
  must not change any output; the tests and the benchmarks below show that.
- Rules get tests with real sentences, including ones that must *not* match.

## Changing retrieval, annotation or conflict rules

These change benchmark scores, so measure before and after:

```bash
# once: fetch the datasets (see benchmarks/README.md)
python benchmarks/run_all.py                         # ~1-2 minutes, no LLM
python benchmarks/run_all.py --embedder model2vec    # with the vector ranker
python benchmarks/updates_bench.py                   # contradiction detection
```

Put the before and after numbers in the pull request. When you tune a rule,
write a few fresh held-out cases first and measure on them once at the end,
so the gain is not tuned to the cases you looked at. When you compare with
another memory system, label each of its rows with its mode (for example
Mem0 `infer=True` or `infer=False`).

The LLM-judged scripts (`qa_bench.py`, `lme_qa_bench.py`) cost money in API
calls. Maintainers run them; you don't need to.

## Pull requests

1. Branch from `main` and keep the change focused on one thing.
2. Add or update tests; `pytest` must pass.
3. Run the complexity check above.
4. Add a line under **Unreleased** in `CHANGELOG.md` for anything a user
   would notice.
5. Update the docs in `docs/` if you changed behaviour or configuration.
6. Add a dated entry to [docs/decisions.md](docs/decisions.md) for any
   decision a later reader would ask "why?" about (a default, a trade-off, a
   thing you chose not to do), with the reason.

Releases are cut by the maintainer; see [docs/releasing.md](docs/releasing.md),
which includes updating the agent-facing content set in `content/docs/` as
a required release step.

## License

By contributing you agree that your work is released under the
[Apache-2.0](LICENSE) license.
