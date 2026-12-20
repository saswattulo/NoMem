"""Validate the frozen cost heuristic at 4k on 50 disjoint LongMemEval-S questions.

The development sample was the first even-spaced 100 answerable histories
returned by longmemeval_bench.select. Exclude their IDs before selecting an
even spread across the remainder; never choose by answer or measured recall.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import validate_packing as validation


def evaluate(index, item, model):
    validation.BUDGETS = (4000,)
    return validation.lme_task(index, item, model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.dataset, args.limit = "longmemeval", 50
    validation.BUDGETS = (4000,)
    data_path = validation.lme.DEFAULT_DATA
    data = json.loads(data_path.read_text())
    excluded = {item["question_id"] for item in validation.lme.select(data, 100)}
    heldout = validation.lme.select([x for x in data if x["question_id"] not in excluded], args.limit)
    assert len(heldout) == 50 and not excluded.intersection(x["question_id"] for x in heldout)
    manifest = {
        "wrapper_sha256": validation.digest(Path(__file__)),
        "question_ids": [q["question_id"] for q in heldout],
        "excluded_ids": sorted(excluded),
        "budget": 4000,
    }
    # The main harness validates the dataset, model, source and worker count;
    # the additional sidecar validates the sampling wrapper and chosen IDs.
    directory = validation.checkpoint_directory(args, data_path, len(heldout))
    path = directory / "heldout.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Holdout sample or wrapper differs")
    elif list(directory.glob("group-*.json")):
        raise ValueError("Missing holdout sample manifest")
    else:
        validation.atomic_json(path, manifest)
    rows, pending = [], {}
    for index, item in enumerate(heldout):
        path = directory / f"group-{index:04d}.json"
        if path.exists():
            rows.extend(json.loads(path.read_text()))
        else:
            pending[index] = item
    resumed = len(heldout) - len(pending)
    print(f"Holdout: {resumed}/{len(heldout)} groups checkpointed", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate, i, item, args.model): i for i, item in pending.items()}
        for done, future in enumerate(as_completed(futures), resumed + 1):
            result = future.result()
            validation.atomic_json(directory / f"group-{futures[future]:04d}.json", result)
            rows.extend(result)
            if done % 10 == 0:
                print(f"Holdout: {done}/{len(heldout)} ({time.perf_counter()-start:.1f}s)", flush=True)
    validation.atomic_json(args.out, {
        "dataset": "longmemeval", "sample": "disjoint holdout", "embedder": "model2vec",
        "workers": args.workers, "wall_seconds": round(time.perf_counter()-start, 2),
        "resumed_groups": resumed, "results": validation.summarize(rows),
    })
    print(args.out.read_text())


if __name__ == "__main__":
    main()
