"""Convert official ContractNLI JSON to the local, gold-separated runner format."""
import argparse
import hashlib
import json
from pathlib import Path


def convert(data, split):
    labels = data["labels"]
    seen = set()
    for doc in data["documents"]:
        doc_id = str(doc["id"])
        if doc_id in seen:
            raise ValueError(f"duplicate document ID: {doc_id}")
        seen.add(doc_id)
        text = doc["text"]
        messages = []
        blank = set()
        for i, (start, end) in enumerate(doc["spans"]):
            if not 0 <= start < end <= len(text):
                raise ValueError(f"invalid span {doc_id}:{i}")
            if not text[start:end].strip():
                blank.add(str(i))
                continue
            messages.append({"id": str(i), "text": text[start:end]})
        annotations = doc["annotation_sets"]
        if len(annotations) != 1:
            raise ValueError("multiple annotations require an explicit adjudication policy")
        queries = []
        for key, ann in sorted(annotations[0]["annotations"].items()):
            label = ann["choice"]
            if label not in {"Entailment", "Contradiction", "NotMentioned"}:
                raise ValueError(f"unknown choice {label}")
            gold = [str(i) for i in ann["spans"]]
            if any(not 0 <= i < len(doc["spans"]) for i in ann["spans"]):
                raise ValueError(f"invalid gold index {doc_id}:{key}")
            if bool(gold) != (label != "NotMentioned"):
                raise ValueError(f"gold/label mismatch {doc_id}:{key}")
            if blank.intersection(gold):
                continue  # exclude the whole unmappable query, never shorten gold
            queries.append({"id": key, "text": labels[key]["hypothesis"],
                            "label": label, "gold": gold})
        yield {"domain": "legal", "split": split, "corpus_id": f"contract-{doc_id}",
               "group": doc_id, "messages": messages, "queries": queries}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--split", choices=["train", "dev", "test"], required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = args.input.read_bytes()
    rows = list(convert(json.loads(raw), args.split))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(json.dumps({"source_sha256": hashlib.sha256(raw).hexdigest(),
                      "split": args.split, "documents": len(rows),
                      "queries": sum(len(r["queries"]) for r in rows)}))


if __name__ == "__main__":
    main()
