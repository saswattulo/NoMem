"""Private input adapters. Use only licensed local inputs. Never export raw rows."""

import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261231
REV = "cc39aeb4afdf33909ee1412188bf89035950c2eb"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def chunks(page, prefix):
    # Consecutive blocks of 220 whitespace-delimited words, no overlap.
    words = list(re.finditer(r"\S+", page))
    return [
        dict(
            id=f"{prefix}:{i // 220}",
            text=page[words[i].start() : words[min(i + 219, len(words) - 1)].end()],
        )
        for i in range(0, len(words), 220)
    ]


def match(parts, snippet):
    needle = norm(snippet)
    strings = [norm(p["text"]) for p in parts]
    hay = "".join(strings)
    start = hay.find(needle)
    if not needle or start < 0 or hay.find(needle, start + 1) >= 0:
        return []
    offset = 0
    ids = []
    for p, text in zip(parts, strings):
        if offset < start + len(needle) and offset + len(text) > start:
            ids.append(p["id"])
        offset += len(text)
    return ids


def finance(root):
    qs = list(map(json.loads, (root / "open_source.jsonl").read_text().splitlines()))
    meta = {
        r["doc_name"]: r
        for r in map(
            json.loads, (root / "document_information.jsonl").read_text().splitlines()
        )
    }
    companies = sorted({q["company"] for q in qs})
    random.Random(SEED).shuffle(companies)
    assert len(qs) == 150 and len(companies) == 32
    manifest = {
        "revision": REV,
        "files": {
            f: digest(root / f)
            for f in ["open_source.jsonl", "document_information.jsonl"]
        },
    }
    for split, selected in [("dev", companies[:3]), ("test", companies[8:16])]:
        docs = defaultdict(list)
        counts = Counter()
        hashes = {}
        for i, q in enumerate(qs):
            if q["company"] in selected:
                docs[q["doc_name"]].append((i, q))
        out = []
        for doc, items in sorted(docs.items()):
            assert Path(doc).name == doc
            pages = (root / (doc + ".txt")).read_text().split(chr(12))
            if pages[-1] == "":
                pages.pop()
            hashes[digest(root / (doc + ".pdf"))] = digest(root / (doc + ".txt"))
            blocks = [chunks(page, str(i)) for i, page in enumerate(pages)]
            counts["pages"] += len(pages)
            counts["empty_pages"] += sum(not b for b in blocks)
            queries = []
            for i, q in items:
                assert q["company"] == items[0][1]["company"]
                counts["selected"] += 1
                if any(e["doc_name"] != doc for e in q["evidence"]):
                    counts["multiple_docs"] += 1
                    continue
                mapped = []
                pages_gold = set()
                exact = True
                for e in q["evidence"]:
                    n = e["evidence_page_num"]
                    if not 0 <= n < len(blocks) or not blocks[n]:
                        break
                    ids = match(blocks[n], e["evidence_text"])
                    if not ids:
                        words = lambda x: set(re.findall(r"[a-z0-9]+", x.lower()))
                        ref = words(e["evidence_text_full_page"])
                        if not ref or len(ref & words(pages[n])) / len(ref) < 0.9:
                            break
                        exact = False
                    pages_gold.add(str(n))
                    mapped.extend(ids)
                else:
                    if pages_gold:
                        numeric = "numerical" in (
                            q["question_reasoning"] or ""
                        ).lower() or re.search(r"\d", str(q["answer"]))
                        label = (
                            "date"
                            if re.search(
                                r"\b(when|what date|which year)\b", q["question"], re.I
                            )
                            else ("numeric" if numeric else "other")
                        )
                        queries.append(
                            dict(
                                id=str(i),
                                text=q["question"],
                                label=label,
                                pages=sorted(pages_gold),
                                gold=sorted(set(mapped)) if exact else [],
                            )
                        )
                        counts["mapped" if exact else "page_only"] += 1
                        continue
                counts["unmapped"] += 1
            if queries:
                out.append(
                    dict(
                        domain="finance",
                        split=split,
                        group=str(companies.index(items[0][1]["company"])),
                        period=meta[doc]["doc_period"],
                        corpus_id=str(sorted(meta).index(doc)),
                        messages=sum(blocks, []),
                        queries=queries,
                    )
                )
        dest = root / f"finance-{split}.jsonl"
        dest.write_text("".join(json.dumps(x) + "\n" for x in out))
        manifest[split] = dict(
            counts=counts,
            groups=len(selected),
            retained_groups=len({x["group"] for x in out}),
            documents=len(docs),
            retained_docs=len(out),
            sha256=digest(dest),
            pdf_to_text=hashes,
        )
    return manifest


def bio(questions, articles, distractors):
    # Articles and independent distractors keyed by canonical PubMed ID.
    if not distractors or set(articles) & set(distractors):
        raise ValueError("need distinct distractor pool")
    refs = []
    components = []
    for i, q in enumerate(questions):
        ids = {
            str(x).rstrip("/").split("/")[-1]
            for x in q["documents"] + [s["document"] for s in q["snippets"]]
        }
        refs.append(ids)
        merged = {i}
        remaining = []
        for keys, indices in components:
            if ids & keys:
                ids = ids | keys
                merged.update(indices)
            else:
                remaining.append((keys, indices))
        components = remaining + [(ids, merged)]
    if len(components) < 2:
        raise ValueError("inseparable component: review official temporal split")
    rng = random.Random(SEED)
    rng.shuffle(components)
    pool = sorted(distractors)
    rng.shuffle(pool)
    if len(pool) < len(components) or set(pool) & set.union(*refs):
        raise ValueError("insufficient disjoint distractors")
    counts = Counter()
    rows = []
    for j, (ids, indices) in enumerate(components):
        counts["articles"] += len(ids)
        counts["missing_articles"] += len(ids - set(articles))
        if ids - set(articles):
            counts["missing_source_questions"] += len(indices)
            continue
        docs = {k: articles[k] for k in ids}
        docs[pool[j]] = distractors[pool[j]]
        parts = {k: chunks(docs[k], str(n)) for n, k in enumerate(sorted(docs))}
        if not all(parts.values()):
            raise ValueError("empty article")
        queries = []
        for i in sorted(indices):
            q = questions[i]
            mapped = [
                match(parts[s["document"].rstrip("/").split("/")[-1]], s["text"])
                for s in q["snippets"]
            ]
            if not mapped or not all(mapped):
                counts["unmapped"] += 1
                continue
            queries.append(
                dict(
                    id=str(i),
                    text=q["body"],
                    label=q["type"],
                    gold=sorted(set(sum(mapped, []))),
                )
            )
        if queries:
            rows.append(
                dict(
                    domain="biomedical",
                    group=str(j),
                    corpus_id=str(j),
                    split="dev" if j % 4 == 0 else "test",
                    messages=sum(parts.values(), []),
                    queries=queries,
                )
            )
    return rows, counts


if __name__ == "__main__":
    root = Path(sys.argv[2])
    if sys.argv[1] == "finance":
        print(json.dumps(finance(root), indent=2))
    elif sys.argv[1] == "bio":
        load = lambda n: json.loads((root / n).read_text())
        rows, counts = bio(
            load("questions.json")["questions"],
            load("articles.json"),
            load("distractors.json"),
        )
        (root / "biomedical.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        print(json.dumps(counts))
    else:
        raise SystemExit("finance or bio")
