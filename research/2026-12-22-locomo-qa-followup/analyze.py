"""Compare two existing LoCoMo QA row files; no API calls or dependencies."""
import argparse
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

CATEGORIES = ("single-hop", "multi-hop", "temporal", "open-domain")


def read_rows(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["qid"]
        if qid in rows:
            raise ValueError(f"duplicate question ID in {path}: {qid}")
        if row.get("system") != "nomem":
            raise ValueError(f"expected native nomem rows: {qid}")
        if row.get("category") not in CATEGORIES:
            raise ValueError(f"unexpected category: {qid}")
        if type(row.get("correct")) is not bool and (
            type(row.get("correct")) is not int or row["correct"] not in (0, 1)
        ):
            raise ValueError(f"invalid verdict: {qid}")
        rows[qid] = row
    if not rows:
        raise ValueError("no rows")
    return rows


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


def gold_words_present(row):
    gold = words(row["gold"])
    return bool(gold) and gold <= words(row["context"])


def stats(pairs, replicates, seed):
    n = len(pairs)
    diffs = [int(b["correct"]) - int(a["correct"]) for a, b in pairs]
    clusters = defaultdict(list)
    for (a, _), d in zip(pairs, diffs):
        clusters[a["conv"]].append(d)
    groups = list(clusters.values())
    rng = random.Random(seed)
    boot = []
    for _ in range(replicates):
        picks = rng.choices(groups, k=len(groups))
        boot.append(100 * sum(map(sum, picks)) / sum(map(len, picks)))
    boot.sort()
    transitions = Counter(
        ("correct" if a["correct"] else "wrong") + "_to_" +
        ("correct" if b["correct"] else "wrong") for a, b in pairs
    )
    improved = transitions["wrong_to_correct"]
    regressed = transitions["correct_to_wrong"]
    def side(index):
        rows = [p[index] for p in pairs]
        present = [r for r in rows if gold_words_present(r)]
        return {
            "J": 100 * statistics.mean(r["correct"] for r in rows),
            "F1": 100 * statistics.mean(r["f1"] for r in rows),
            "avg_context_tokens": statistics.mean(r["context_tokens"] for r in rows),
            "gold_word_proxy_pct": 100 * len(present) / n,
            "wrong_despite_gold_words": sum(not r["correct"] for r in present),
            "wrong_without_all_gold_words": sum(not r["correct"] for r in rows if not gold_words_present(r)),
        }
    return {
        "n": n, "conversation_clusters": len(groups),
        "baseline": side(0), "alternative": side(1),
        "delta_J_pp": 100 * sum(diffs) / n,
        "cluster_bootstrap_95pct_ci_pp": [
            boot[int(0.025 * (replicates - 1))],
            boot[int(0.975 * (replicates - 1))],
        ],
        "transitions": dict(transitions),
        "improved": improved, "regressed": regressed,
        "unchanged": n - improved - regressed,
    }


def compare(a, b, replicates=10000, seed=20261222):
    if set(a) != set(b):
        raise ValueError("question IDs differ; do not silently intersect runs")
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates required")
    pairs = [(a[q], b[q]) for q in sorted(a)]
    for x, y in pairs:
        for field in ("conv", "category", "question", "gold"):
            if x[field] != y[field]:
                raise ValueError(f"mismatched {field}: {x['qid']}")
    groups = {"overall": pairs}
    groups.update({cat: [p for p in pairs if p[0]["category"] == cat] for cat in CATEGORIES})
    return {
        "method": {
            "seed": seed, "replicates": replicates, "cluster": "conversation",
            "notes": [
                "Exploratory percentile intervals; only ten LoCoMo conversations.",
                "Gold-word co-occurrence is a lexical proxy, NOT evidence recall.",
                "No inference about causation or evidence position from these metrics.",
            ],
        },
        "metrics": {name: stats(group, replicates, seed) for name, group in groups.items() if group},
        "changed_ids": [
            {"qid": x["qid"], "category": x["category"],
             "baseline_correct": bool(x["correct"]), "alternative_correct": bool(y["correct"]),
             "baseline_gold_word_proxy": gold_words_present(x),
             "alternative_gold_word_proxy": gold_words_present(y),
             "baseline_context_tokens": x["context_tokens"],
             "alternative_context_tokens": y["context_tokens"]}
            for x, y in pairs if x["correct"] != y["correct"]
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline")
    p.add_argument("alternative")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replicates", type=int, default=10000)
    args = p.parse_args()
    result = compare(read_rows(args.baseline), read_rows(args.alternative), args.replicates)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
