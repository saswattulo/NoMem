"""Paired bootstrap confidence intervals for answer-accuracy results.

``qa_bench.py`` and ``lme_qa_bench.py`` write one row per (system, question)
to ``*_rows.jsonl`` with a ``correct`` field. This script resamples the
questions with replacement and reports, for each pair of systems, the
accuracy gap and its 95% interval. The systems are compared on the same
resampled questions (a paired bootstrap), so the interval reflects which
questions were asked, not only how each system did. No LLM calls.

Rows for one system can come from a different run's file, as long as the
question ids match. When two files hold the same system, the later file
wins, so list the newest run last. The published LoCoMo intervals:

    python benchmarks/bootstrap_ci.py \\
        benchmarks/results/qa_openai_gpt-4o-mini_b1000-potion_rows.jsonl \\
        benchmarks/results/qa_openai_gpt-4o-mini_b1000-potion-infer_rows.jsonl \\
        benchmarks/results/qa_openai_gpt-4o-mini_b1000-potion-weeks2_rows.jsonl \\
        --systems nomem-search,nomem,mem0-infer,mem0 --by-category
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import defaultdict


def load(paths: list[str]) -> tuple[dict, dict]:
    """-> ({system: {qid: correct}}, {qid: category}). Later files win on duplicates."""
    scores: dict[str, dict[str, int]] = defaultdict(dict)
    cats: dict[str, str] = {}
    for path in paths:
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                scores[r["system"]][r["qid"]] = int(bool(r["correct"]))
                cats[r["qid"]] = r.get("category") or r.get("type") or ""
    return scores, cats


def paired_ci(a: dict, b: dict, qids: list[str], n: int = 10_000, seed: int = 0):
    """Gap (a - b) in points and its 95% percentile interval."""
    rng = random.Random(seed)
    diff = [a[q] - b[q] for q in qids]
    m = len(diff)
    gap = 100 * sum(diff) / m
    boots = sorted(100 * sum(diff[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return gap, boots[int(0.025 * n)], boots[int(0.975 * n) - 1]


def single_ci(a: dict, qids: list[str], n: int = 10_000, seed: int = 0):
    rng = random.Random(seed)
    xs = [a[q] for q in qids]
    m = len(xs)
    boots = sorted(100 * sum(xs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return 100 * sum(xs) / m, boots[int(0.025 * n)], boots[int(0.975 * n) - 1]


def report(scores: dict, qids: list[str], systems: list[str], n: int, label: str) -> None:
    print(f"\n{label} ({len(qids)} questions)")
    for s in systems:
        acc, lo, hi = single_ci(scores[s], qids, n)
        print(f"  {s:<14} {acc:6.2f}  [{lo:5.1f}, {hi:5.1f}]")
    for s, t in itertools.combinations(systems, 2):
        gap, lo, hi = paired_ci(scores[s], scores[t], qids, n)
        print(f"  {s} - {t}: {gap:+.1f}  [{lo:+.1f}, {hi:+.1f}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rows", nargs="+", help="*_rows.jsonl files")
    ap.add_argument("--systems", help="comma-separated, in order (default: all found)")
    ap.add_argument("--n", type=int, default=10_000, help="bootstrap resamples")
    ap.add_argument("--by-category", action="store_true", help="also per question type")
    args = ap.parse_args()

    scores, cats = load(args.rows)
    systems = args.systems.split(",") if args.systems else sorted(scores)
    missing = [s for s in systems if s not in scores]
    if missing:
        raise SystemExit(f"no rows for: {', '.join(missing)} (found {', '.join(sorted(scores))})")
    qids = sorted(set.intersection(*(set(scores[s]) for s in systems)))
    report(scores, qids, systems, args.n, "All")
    if args.by_category:
        for cat in sorted({cats[q] for q in qids}):
            report(scores, [q for q in qids if cats[q] == cat], systems, args.n, cat)


if __name__ == "__main__":
    main()
