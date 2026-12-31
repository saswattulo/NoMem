"""Offline domain-transfer evidence audit. No generative API calls or raw text output."""
import argparse
import hashlib
import json
import platform
import resource
import random
import re
import statistics
import time
import warnings
from pathlib import Path

from nomem import (ConflictConfig, HashingEmbedder, Model2VecEmbedder, NoMem,
                   OpenAICounter, ScriptCounter, SentenceTransformerEmbedder)


def read_corpora(path):
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        raise ValueError("empty dataset")
    corpus_keys = set()
    group_splits = {}
    for r in rows:
        key = (r["domain"], r["corpus_id"])
        if key in corpus_keys:
            raise ValueError(f"duplicate corpus: {key}")
        corpus_keys.add(key)
        if r["split"] not in {"train", "dev", "test"}:
            raise ValueError("unknown split")
        g = (r["domain"], r["group"])
        if g in group_splits and group_splits[g] != r["split"]:
            raise ValueError(f"group split leakage: {g}")
        group_splits[g] = r["split"]
        ids = [m["id"] for m in r["messages"]]
        if not ids or len(set(ids)) != len(ids) or any(
                not isinstance(m["id"], str) or not m["text"].strip() for m in r["messages"]):
            raise ValueError(f"invalid corpus messages: {key}")
        qids = set()
        for q in r["queries"]:
            if q["id"] in qids or not q["text"].strip() or not set(q["gold"]) <= set(ids):
                raise ValueError(f"invalid question or evidence: {key}/{q['id']}")
            qids.add(q["id"])
        if not qids:
            raise ValueError(f"no questions: {key}")
    return rows


def profile_lookup(profile, domain, query):
    """Only append aliases for one matched concept; no gold, answers or IDs."""
    mapping = profile.get("domains", {}).get(domain, {})
    normalized = " ".join(query.casefold().split())
    def match(term):
        return re.search(r"(?<!\w)" + re.escape(term.casefold()) + r"(?!\w)", normalized)
    groups = [terms for terms in mapping.values() if any(match(t) for t in terms)]
    if len(groups) != 1:
        return query, False
    terms = [t for t in groups[0] if not match(t)]
    return query + (" " + " ".join(terms[:4]) if terms else ""), bool(terms)


def create_embedder(mode, model):
    if mode == "rules":
        return None
    if mode == "hash":
        return HashingEmbedder()
    if not model:
        raise ValueError("supply a pinned local --model directory for neural embeddings")
    if mode == "potion":
        return Model2VecEmbedder(model)
    return SentenceTransformerEmbedder(model, local_files_only=True)


def packed_ids(result):
    return {entry.ref for entry in result.log
            if entry.action in {"added", "retrieved"} and isinstance(entry.ref, int)}


def scope_check(mem, foreign_id, query):
    hits = mem.search(query, 200, scope="user")
    packed = mem.build_context(query, scope="user")
    if foreign_id in {m.id for m in hits} | packed_ids(packed):
        raise AssertionError("cross-tenant evidence ID")
    if any(x.session_id != "active" for x in mem.search(query, 200, scope="session")):
        raise AssertionError("cross-session leak in session scope")
    if packed_ids(mem.build_context(query, scope="session")):
        raise AssertionError("archival leak into empty active session")
    if packed.tokens_used > mem.max_tokens:
        raise AssertionError("counter budget exceeded")


def run_corpus(corpus, mode, budget, counter, embedder, profile):
    # Per-corpus index, source spans in archival session, active session empty.
    # Disable fact cards/annotation intentionally for document evidence audit.
    # Foreign user has the same matching text as the first source span.
    opts = dict(counter=counter, embedder=embedder, facts_ratio=0, annotate=False,
                conflicts=ConflictConfig(enabled=False), guard_memories=True, strict_budget=True,
                resolve_dates=False)
    archive = NoMem.deep_retrieval(max_tokens=budget, user_id="target", session_id="archive", **opts)
    try:
        foreign = NoMem.deep_retrieval(max_tokens=budget, db=archive.store, user_id="foreign",
                                      session_id="archive", **opts)
        reader = NoMem.deep_retrieval(max_tokens=budget, db=archive.store, user_id="target",
                                     session_id="active", scope="user", **opts)
        start = time.perf_counter()
        id_map = {}
        for i, source in enumerate(corpus["messages"]):
            msg = archive.add_user(source["text"], timestamp=1700000000 + i)
            id_map[msg.id] = source["id"]
        ingest_ms = (time.perf_counter() - start) * 1000
        decoy = foreign.add_user(corpus["messages"][0]["text"], timestamp=1700000000)
        scope_check(reader, decoy.id, corpus["messages"][0]["text"][:256])
        rows = []
        for q in corpus["queries"]:
            query, expanded = profile_lookup(profile, corpus["domain"], q["text"])
            t0 = time.perf_counter()
            candidates = reader.search(query, 200, scope="user")
            search_ms = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            ctx = reader.build_context(query, scope="user")
            context_ms = (time.perf_counter() - t0) * 1000
            candidate_native = {m.id for m in candidates}
            packed_native = packed_ids(ctx)
            if (candidate_native | packed_native) - set(id_map):
                raise AssertionError("unexpected evidence ID or tenant leak")
            if ctx.tokens_used > budget:
                raise AssertionError("context budget overrun")
            ranked = [id_map[m.id] for m in candidates]
            packed = {id_map[m] for m in packed_native}
            gold = set(q["gold"])
            # No-gold controls have null recall, never artificial 100% recall.
            recall = lambda ids: len(gold & set(ids)) / len(gold) if gold else None
            rows.append(dict(domain=corpus["domain"], split=corpus["split"],
                             corpus_id=corpus["corpus_id"], group=corpus["group"],
                             qid=q["id"], label=q.get("label"), gold_n=len(gold),
                             r1=recall(ranked[:1]), r5=recall(ranked[:5]),
                             r20=recall(ranked[:20]), r200=recall(ranked),
                             context_recall=recall(packed),
                             all_evidence=(gold <= packed) if gold else None,
                             first_gold_rank=next((i+1 for i, x in enumerate(ranked) if x in gold), None),
                             candidates=len(ranked), packed=len(packed),
                             tokens=ctx.tokens_used, budget=budget, mode=mode,
                             profile_expanded=expanded, search_ms=search_ms, context_ms=context_ms,
                             ingest_ms=ingest_ms, spans=len(id_map), first_query=not rows, hits=len(gold & packed)))
            if corpus["domain"] in {"finance","biomedical"}:
                # Independent coarse location metric. Never award span credit for page matches.
                locations = set(q.get("pages", [])) or {x.split(":")[0] for x in gold}
                def coarse(ids):
                    return len(locations & {x.split(":")[0] for x in ids}) / len(locations)
                rows[-1].update(location_n=len(locations), location_recall=coarse(packed),
                                location_r200=coarse(ranked), location_complete=coarse(packed)==1)
        return rows
    finally:
        # Store-scoped cached matrices cannot survive closing an experiment corpus.
        # The embedder is experiment-owned, not shared with any other worker.
        if embedder is not None and hasattr(embedder, "_mats"):
            embedder._mats.clear()
        archive.close()


def summary(rows):
    positives = [r for r in rows if r["gold_n"]]
    def mean(key, data):
        return statistics.mean(r[key] for r in data) if data else None
    def p95(key):
        data = sorted(r[key] for r in rows)
        return data[min(len(data)-1, max(0, (95*len(data)+99)//100-1))]
    pooled = (sum(r["context_recall"]*r["gold_n"] for r in positives) /
              sum(r["gold_n"] for r in positives)) if positives else None
    return {"queries": len(rows), "positive": len(positives), "no_gold": len(rows)-len(positives),
            **{key: mean(key, positives) for key in ("r1","r5","r20","r200","context_recall","all_evidence")},
            "pooled_context_recall": pooled, "mean_tokens": mean("tokens", rows),
            "p50_context_ms": statistics.median(r["context_ms"] for r in rows),
            "p95_context_ms": p95("context_ms"), "p95_search_ms": p95("search_ms")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["train", "dev", "test"], required=True)
    p.add_argument("--mode", choices=["rules", "hash", "potion", "sentence"], default="rules")
    p.add_argument("--model", help="Pinned local model path")
    p.add_argument("--budget", type=int, default=4000)
    p.add_argument("--counter", choices=["script", "openai"], default="script")
    p.add_argument("--profile", type=Path, help="Frozen aliases JSON; no tuning on test")
    p.add_argument("--limit-corpora", type=int, help="Whole groups only; smoke/dev, not final test")
    p.add_argument("--seed", type=int, default=20261231)
    args = p.parse_args()
    if args.split == "test" and args.limit_corpora is not None:
        p.error("test must be complete: use dev for smoke")
    if args.mode in {"potion", "sentence"} and (not args.model or not Path(args.model).is_dir()):
        p.error("neural models must be present in a pinned local directory")
    profile = json.loads(args.profile.read_text()) if args.profile else {}
    for concepts in profile.get("domains", {}).values():
        for aliases in concepts.values():
            if not 1 <= len(aliases) <= 8 or any(not isinstance(t, str) or not t.strip() or len(t)>80 for t in aliases):
                p.error("invalid alias profile")
    counter = ScriptCounter() if args.counter == "script" else OpenAICounter("gpt-4o")
    corpora = [r for r in read_corpora(args.input) if r["split"] == args.split]
    if not corpora:
        p.error("no corpora in chosen split")
    random.Random(args.seed).shuffle(corpora)
    if args.limit_corpora:
        chosen = {(r["domain"],r["group"]) for r in corpora[:args.limit_corpora]}
        corpora = [r for r in corpora if (r["domain"],r["group"]) in chosen]
    args.out.mkdir(parents=True, exist_ok=False)
    warnings.filterwarnings("error", message="embedder failed, message.*", category=RuntimeWarning)
    embedder = create_embedder(args.mode, args.model)
    rows = []
    # Flush each corpus to disk; on interruption preserve partial rows and no summary.
    with (args.out/"rows.jsonl").open("w", encoding="utf-8") as f:
        for corpus in corpora:
            batch = run_corpus(corpus, args.mode, args.budget, counter, embedder, profile)
            rows.extend(batch)
            for row in batch:
                f.write(json.dumps(row) + "\n")
            f.flush()
    result = {
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "profile_sha256": hashlib.sha256(args.profile.read_bytes()).hexdigest() if args.profile else None,
        "python": platform.python_version(), "seed": args.seed, "counter": counter.signature(),
        "mode": args.mode, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "model": Path(args.model).name if args.model else None, "split": args.split, "budget": args.budget,
        "scope": "user", "corpora": len(corpora), "api_calls": 0, "api_cost_usd": 0,
        "by_domain": {d: summary([r for r in rows if r["domain"] == d]) for d in sorted({r["domain"] for r in rows})},
        "overall": summary(rows)}
    (args.out/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
