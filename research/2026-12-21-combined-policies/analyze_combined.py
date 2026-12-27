"""Paired factorial contrasts, cluster bootstrap, subgroup and novelty-split summaries."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

import numpy as np

from validate_combined import BUDGETS, POLICIES

CONTRASTS = {
    "adaptive_k_vs_legacy": {"adaptive_k": 1, "legacy": -1},
    "archive_vs_adaptive_k": {"adaptive_k_archive": 1, "adaptive_k": -1},
    "cost_vs_adaptive_k": {"adaptive_k_cost": 1, "adaptive_k": -1},
    "combined_vs_legacy": {"combined": 1, "legacy": -1},
    "combined_vs_adaptive_k": {"combined": 1, "adaptive_k": -1},
    "combined_vs_cost": {"combined": 1, "adaptive_k_cost": -1},
    "combined_vs_archive": {"combined": 1, "adaptive_k_archive": -1},
    "allocation_packing_interaction": {
        "combined": 1, "adaptive_k_cost": -1, "adaptive_k_archive": -1, "adaptive_k": 1,
    },
}


def load_groups(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    groups = []
    for index in range(manifest["groups"]):
        rows = json.loads((directory / f"group-{index:04d}.json").read_text())
        if rows:
            groups.append(rows)
    return manifest, groups


def paired_stats(groups, budget, metric, contrast, replicates, seed):
    clusters = []
    for group in groups:
        pairs = defaultdict(dict)
        for r in group:
            if r["budget"] == budget:
                pairs[r["qid"]][r["mode"]] = r[metric]
        assert all(set(v) == set(POLICIES) for v in pairs.values())
        clusters.append([sum(coef * v[mode] for mode, coef in contrast.items())
                         for v in pairs.values()])
    clusters = [g for g in clusters if g]
    if not clusters:
        return None
    vals = np.array([x for group in clusters for x in group])
    stats = np.array([(sum(group), len(group)) for group in clusters])
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(clusters), size=(replicates, len(clusters)))
    estimates = 100 * stats[index, 0].sum(axis=1) / stats[index, 1].sum(axis=1)
    lo, hi = np.quantile(estimates, [.025, .975])
    return {
        "questions": len(vals), "groups": len(clusters),
        "delta_pp": round(100 * float(vals.mean()), 4),
        "bootstrap_95_pct_interval_pp": [round(float(lo), 4), round(float(hi), 4)],
        "positive": int(np.sum(vals > 1e-12)), "negative": int(np.sum(vals < -1e-12)),
        "zero": int(np.sum(np.abs(vals) <= 1e-12)),
    }


def simple_summary(rows):
    results = []
    types = sorted({r["question_type"] for r in rows})
    for question_type in types:
        for budget in BUDGETS:
            for mode in POLICIES:
                subset = [r for r in rows if r["question_type"] == question_type and
                          r["budget"] == budget and r["mode"] == mode]
                if subset:
                    results.append({
                        "type": question_type, "budget": budget, "mode": mode, "questions": len(subset),
                        "recall_pct": round(statistics.fmean(r["recall"] for r in subset)*100, 4),
                        "all_evidence_pct": round(statistics.fmean(r["all"] for r in subset)*100, 4),
                    })
    return results


def analyze(directory, replicates, seed, previous):
    manifest, groups = load_groups(directory)
    rows = [r for group in groups for r in group]
    subsets = {"full": groups}
    if manifest["dataset"] == "longmemeval":
        # The earlier cost-aware experiment preselected 100 development and
        # 50 holdout IDs. Report the other answerable questions separately.
        subsets.update({
            "prior_primary": [[r for r in g if r["qid"] in previous["excluded_ids"]] for g in groups],
            "prior_holdout": [[r for r in g if r["qid"] in previous["question_ids"]] for g in groups],
            "not_in_prior_150": [[r for r in g if r["qid"] not in previous["all_ids"]] for g in groups],
        })
    comparisons = []
    split_scores = []
    for subset, subset_groups in subsets.items():
        for budget in BUDGETS:
            for mode in POLICIES:
                measurements = [r for g in subset_groups for r in g
                                if r["mode"] == mode and r["budget"] == budget]
                if measurements:
                    split_scores.append({
                        "subset": subset, "budget": budget, "mode": mode,
                        "questions": len(measurements),
                        "recall_pct": round(100 * statistics.fmean(r["recall"] for r in measurements), 4),
                        "all_evidence_pct": round(100 * statistics.fmean(r["all"] for r in measurements), 4),
                    })
            for name, contrast in CONTRASTS.items():
                stat = paired_stats(subset_groups, budget, "recall", contrast, replicates, seed)
                if stat:
                    comparisons.append({"subset": subset, "budget": budget, "contrast": name, **stat})
    return {"run": directory.name, "dataset": manifest["dataset"],
            "embedder": "model2vec" if manifest["model_sha256"] else "none",
            "comparisons": comparisons, "split_scores": split_scores, "by_type": simple_summary(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    previous_path = Path(__file__).resolve().parents[1] / "2026-12-21-cost-aware-packing/holdout-sample.json"
    previous = json.loads(previous_path.read_text())
    previous["all_ids"] = set(previous["excluded_ids"]) | set(previous["question_ids"])
    assert len(previous["all_ids"]) == 150
    result = {"replicates": args.replicates, "seed": args.seed, "runs": [
        analyze(p, args.replicates, args.seed, previous) for p in args.checkpoints
    ]}
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
