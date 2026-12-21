"""Summarize paired changes and exploratory cluster bootstrap intervals.

Pass the completed checkpoint directories from validate_archival.py.
LoCoMo groups are conversations; LongMemEval groups are individual questions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def analyze(directory, replicates, seed):
    manifest = json.loads((directory / "manifest.json").read_text())
    groups = [json.loads((directory / f"group-{i:04d}.json").read_text())
              for i in range(manifest["groups"])]
    output = []
    for budget in (1000, 2000, 4000):
        pairs = []
        for group in groups:
            auto = {r["qid"]: r for r in group if r["budget"] == budget and r["mode"] == "auto"}
            fixed = {r["qid"]: r for r in group if r["budget"] == budget and r["mode"] == "0.3"}
            assert auto.keys() == fixed.keys()
            pairs.append([(auto[q]["recall"] - fixed[q]["recall"], auto[q]["boosted"]) for q in auto])
        stats = np.array([(sum(d for d, _ in group), len(group)) for group in pairs])
        deltas = [d for group in pairs for d, _ in group]
        rng = np.random.default_rng(seed)
        index = rng.integers(0, len(groups), size=(replicates, len(groups)))
        estimates = 100 * stats[index, 0].sum(axis=1) / stats[index, 1].sum(axis=1)
        lo, hi = np.quantile(estimates, [0.025, 0.975])
        output.append({
            "budget": budget, "questions": len(deltas),
            "delta_pp": round(100 * sum(deltas) / len(deltas), 4),
            "bootstrap_95_pct_interval_pp": [round(float(lo), 4), round(float(hi), 4)],
            "improved": sum(d > 0 for d in deltas), "worsened": sum(d < 0 for d in deltas),
            "unchanged": sum(d == 0 for d in deltas),
            "boosted_questions": sum(b for group in pairs for _, b in group),
        })
    return {"dataset": manifest["dataset"], "embedder": "model2vec" if manifest["model_sha256"] else "none",
            "groups": len(groups), "results": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps({
        "replicates": args.replicates, "seed": args.seed,
        "comparisons": [analyze(p, args.replicates, args.seed) for p in args.checkpoints],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
