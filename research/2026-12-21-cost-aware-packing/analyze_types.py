"""Exploratory 4k per-question-type differences from completed checkpoints."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from validate_packing import lme, loc


def analyze(directory, types):
    manifest = json.loads((directory / "manifest.json").read_text())
    groups = defaultdict(list)
    for i in range(manifest["groups"]):
        rows = json.loads((directory / f"group-{i:04d}.json").read_text())
        pair = defaultdict(dict)
        for row in rows:
            if row["budget"] == 4000:
                pair[row["qid"]][row["mode"]] = row["recall"]
        for qid, measurements in pair.items():
            assert set(measurements) == {"rank", "cost"}
            groups[types[manifest["dataset"]][qid]].append(measurements)
    results = []
    for name, measurements in sorted(groups.items()):
        rank = statistics.fmean(m["rank"] for m in measurements) * 100
        cost = statistics.fmean(m["cost"] for m in measurements) * 100
        results.append({"type": name, "questions": len(measurements),
                        "rank_recall_pct": round(rank, 4),
                        "cost_recall_pct": round(cost, 4),
                        "delta_pp": round(cost - rank, 4)})
    return {"checkpoint": directory.name, "dataset": manifest["dataset"],
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    types = {
        "longmemeval": {q["question_id"]: q["question_type"]
                        for q in json.loads(lme.DEFAULT_DATA.read_text())},
        "locomo": {f"{i}:{j}": f"category-{qa.get('category')}"
                   for i, item in enumerate(json.loads(loc.DEFAULT_DATA.read_text()))
                   for j, qa in enumerate(item["qa"])},
    }
    args.out.write_text(json.dumps([analyze(d, types) for d in args.checkpoints], indent=2) + "\n")


if __name__ == "__main__":
    main()
