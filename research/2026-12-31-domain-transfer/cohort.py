"""Select entire groups without retrieval outcomes. Run in fresh private scratch."""

import hashlib, json, random, sys
from pathlib import Path

root = Path(sys.argv[1])
seed = 20261231


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


manifest = {}
seen = set()
for s, n in [("train", 423), ("dev", 61), ("test", 123)]:
    path = root / "contract-nli" / f"{s}.json"
    docs = json.loads(path.read_bytes())["documents"]
    assert len(docs) == n
    blanks = bad = spans = 0
    for d in docs:
        assert d["id"] not in seen
        seen.add(d["id"])
        a = d["annotation_sets"][0]["annotations"]
        assert len(a) == 17
        prev = 0
        empty = set()
        for i, (x, y) in enumerate(d["spans"]):
            assert prev <= x < y <= len(d["text"])
            prev = y
            spans += 1
            if not d["text"][x:y].strip():
                empty.add(i)
        blanks += len(empty)
        bad += sum(bool(empty.intersection(q["spans"])) for q in a.values())
    rows = list(map(json.loads, (root / f"{s}.jsonl").read_text().splitlines()))
    assert sum(len(x["queries"]) for x in rows) == 17 * n - bad
    manifest[s] = dict(
        source=digest(path), groups=n, spans=spans, blank=blanks, excluded=bad
    )
    if s != "train":
        random.Random(seed).shuffle(rows)
        selected = rows[: 3 if s == "dev" else 10]
        out = root / f"legal-{s}.jsonl"
        out.write_text("".join(json.dumps(x) + "\n" for x in selected))
        manifest[s].update(selected=[x["group"] for x in selected], sha256=digest(out))
print(json.dumps(manifest, indent=2))
