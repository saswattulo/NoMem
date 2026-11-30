"""LongMemEval answer accuracy (LLM-judged), the QA score the benchmark publishes.

The LoCoMo counterpart is ``qa_bench.py``; this script does the same for
`LongMemEval <https://github.com/xiaowu0162/LongMemEval>`_ (``longmemeval_s``,
all 500 questions including the 30 abstention ones, as the official
``evaluate_qa.py`` scores them). Each question has its own ~500-turn history.

1. **Context** (no LLM). Each system loads the question's history and builds a
   context of at most ``--budget`` tokens, asked at the question's own date:

   * ``nomem``        - ``NoMem.build_context(query=q)``, the real API.
   * ``nomem-search`` - ``NoMem.search`` results packed best-first, each dated.
   * ``mem0``         - Mem0 OSS with ``infer=False``, packed the same way.
   * ``mem0-infer``   - Mem0 OSS with ``infer=True`` (gpt-4o-mini extracts facts
                        on every ``add``; ~490 paid LLM calls per question).
                        Facts are packed the same way, dated by their turn.
   * ``none``         - no memory: the floor.

2. **Answer** (LLM). LongMemEval's own reader prompt, verbatim from
   ``src/generation/run_generation.py`` (the chain-of-thought variant used for
   its main results), with the context as "History Chats".
3. **Judge** (LLM). LongMemEval's own per-type judge prompts, verbatim from
   ``src/evaluation/evaluate_qa.py`` (``get_anscheck_prompt``); "yes" in the
   reply counts as correct, exactly as that script does.

The paper judges with gpt-4o; this harness defaults to gpt-4o-mini for both
roles (``--judge-model gpt-4o`` matches the paper's judge). NoMem itself never
calls an LLM; the models sit only in this harness.

Resumable: contexts are appended to ``results/lme_contexts_<system>_<setup>.jsonl``
one question at a time and skipped on restart, and every LLM reply is cached
in ``results/qa_cache.jsonl`` (shared with ``qa_bench.py``), so an interrupted
run only pays for calls not yet made.

Usage::

    python benchmarks/lme_qa_bench.py --stage contexts --systems nomem,nomem-search,mem0,none
    OPENAI_API_KEY=... python benchmarks/lme_qa_bench.py --systems nomem,nomem-search,mem0,none
    python benchmarks/lme_qa_bench.py --provider mock --limit 12   # offline smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from nomem import ApproxCounter, NoMem  # noqa: E402
from longmemeval_bench import DEFAULT_DATA, TYPES, _clock, _parse_date  # noqa: E402
from qa_bench import LLM, RESULTS, SEARCH_POOL, _nomem_embedder, run_batches  # noqa: E402

SYSTEMS = ("nomem", "nomem-search", "mem0", "mem0-infer", "none")

# Verbatim from LongMemEval src/generation/run_generation.py (cot=True, no facts).
ANSWER_PROMPT = 'I will give you several history chats between you and a user. Please answer the question based on the relevant chat history. Answer the question step by step: first extract all the relevant information, and then reason over the information to get the answer.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer (step by step):'  # noqa: E501


# Verbatim from LongMemEval src/evaluation/evaluate_qa.py (get_anscheck_prompt).
def get_anscheck_prompt(task, question, answer, response, abstention=False):
    if not abstention:
        if task in ['single-session-user', 'single-session-assistant', 'multi-session']:
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."  # noqa: E501
            prompt = template.format(question, answer, response)
        elif task == 'temporal-reasoning':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."  # noqa: E501
            prompt = template.format(question, answer, response)
        elif task == 'knowledge-update':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."  # noqa: E501
            prompt = template.format(question, answer, response)
        elif task == 'single-session-preference':
            template = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."  # noqa: E501
            prompt = template.format(question, answer, response)
        else:
            raise NotImplementedError
    else:
        template = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."  # noqa: E501
        prompt = template.format(question, answer, response)
    return prompt


def _stamp(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y/%m/%d (%a) %H:%M")


def _pack(items, budget, counter):
    """items: (ts, role, text) best first -> dated lines that fit the budget."""
    used, lines = 0, []
    for ts, role, text in items:
        line = f"[{_stamp(ts)}] {role}: {text}"
        t = counter.count(line) + 1
        if used + t > budget:
            continue
        lines.append(line)
        used += t
    return "\n".join(lines), used


def _turns(item):
    for sid, date, turns in zip(item["haystack_session_ids"], item["haystack_dates"],
                                item["haystack_sessions"]):
        base = _parse_date(date)
        for i, turn in enumerate(turns):
            yield sid, base + i * 30, turn


def _evidence(item) -> list[str]:
    return [t["content"] for _, _, t in _turns(item) if t.get("has_answer")]


def _select(data, limit):
    if limit and limit < len(data):
        step = len(data) / limit
        return [data[int(i * step)] for i in range(limit)]
    return data


def build_contexts(system, items, budget, embedder, path: Path, llm="openai:gpt-4o-mini",
                   ingest_workers=1, max_usd=None):
    """Append one context record per question to ``path``; skip questions already there."""
    if system == "mem0-infer":
        return _build_mem0_infer(items, budget, embedder, path, llm, ingest_workers, max_usd)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                done.add(json.loads(line)["qid"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [x for x in items if x["question_id"] not in done]
    if not todo:
        return
    counter = ApproxCounter()
    emb_kw = _nomem_embedder(embedder) if system.startswith("nomem") else {}
    mem0 = None
    if system == "mem0":
        import logging
        from mem0_bench import Mem0Runner
        logging.getLogger("mem0").setLevel(logging.ERROR)
        mem0 = Mem0Runner(embedder if embedder != "none" else "potion", infer=False, llm="")
    t_start = time.perf_counter()
    try:
        with path.open("a") as f:
            for n, item in enumerate(todo):
                q, now = item["question"], _parse_date(item["question_date"])
                t0 = time.perf_counter()
                if system == "none":
                    text, used = "(no memories)", 0
                elif system.startswith("nomem"):
                    mem = NoMem(max_tokens=budget, counter=ApproxCounter(),
                                session_id=item["question_id"], **emb_kw)
                    for _, ts, turn in _turns(item):
                        mem.add(turn["role"], turn["content"], timestamp=ts)
                    t0 = time.perf_counter()
                    with _clock(now):
                        if system == "nomem":
                            res = mem.build_context(query=q)
                            text, used = res.text, res.tokens_used
                        else:
                            hits = mem.search(q, SEARCH_POOL)
                            text, used = _pack([(h.created_at, h.role, h.dated_content) for h in hits],
                                               budget, counter)
                    mem.close()
                else:
                    m, uid, meta = mem0.fresh(), item["question_id"], {}
                    for _, ts, turn in _turns(item):
                        for mid in mem0.add(m, turn["role"], turn["content"], ts, uid):
                            meta[mid] = (ts, turn["role"], turn["content"])
                    t0 = time.perf_counter()
                    hits = mem0.search(m, q, SEARCH_POOL, uid)
                    text, used = _pack([meta.get(h["id"], (now, "memory", h["memory"]))
                                        for h in hits], budget, counter)
                ev = _evidence(item)
                f.write(json.dumps({
                    "system": system, "budget": budget, "qid": item["question_id"],
                    "type": item["question_type"], "abstention": item["question_id"].endswith("_abs"),
                    "question": q, "question_date": item["question_date"],
                    "gold": str(item["answer"]), "context": text, "context_tokens": used,
                    "evidence_in_context": (sum(e in text for e in ev) / len(ev)) if ev else None,
                    "retrieval_ms": round(1000 * (time.perf_counter() - t0), 2),
                }) + "\n")
                f.flush()
                if (n + 1) % 25 == 0:
                    print(f"  {system} contexts {len(done) + n + 1}/{len(items)} "
                          f"({time.perf_counter() - t_start:.0f}s)", file=sys.stderr)
    finally:
        if mem0 is not None:
            mem0.close()


def _build_mem0_infer(items, budget, embedder, path, llm, workers, max_usd):
    """Mem0 ``infer=True``: questions in parallel threads, turns in order within one.

    Stops taking new questions once the extraction spend passes ``max_usd``.
    Usage per question is appended to ``<path>.usage.jsonl``.
    """
    import logging
    import threading
    from concurrent.futures import as_completed
    from mem0_bench import Mem0Runner
    logging.getLogger("mem0").setLevel(logging.ERROR)
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                done.add(json.loads(line)["qid"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [x for x in items if x["question_id"] not in done]
    if not todo:
        return
    usage_path = path.with_suffix(".usage.jsonl")
    spent0 = 0.0
    if usage_path.exists():
        spent0 = sum(json.loads(x).get("usd") or 0 for x in usage_path.read_text().splitlines())
    from mem0_bench import _Embed
    shared_embed = _Embed(embedder if embedder != "none" else "potion")
    counter = ApproxCounter()
    lock = threading.Lock()
    stop = threading.Event()
    t_start = time.perf_counter()

    def one(item):
        if stop.is_set():
            return
        runner = Mem0Runner(embedder if embedder != "none" else "potion", infer=True, llm=llm,
                            embed=shared_embed)
        try:
            q, now = item["question"], _parse_date(item["question_date"])
            m, uid, born = runner.fresh(), item["question_id"], {}
            n = 0
            for _, ts, turn in _turns(item):
                for mid in runner.add(m, turn["role"], turn["content"], ts, uid):
                    born[mid] = ts
                n += 1
            t0 = time.perf_counter()
            hits = runner.search(m, q, SEARCH_POOL, uid)
            text, used = _pack([(born.get(h["id"], now), "memory", h["memory"]) for h in hits],
                               budget, counter)
            secs = time.perf_counter() - t0
            ev = _evidence(item)
            rec = {
                "system": "mem0-infer", "budget": budget, "qid": item["question_id"],
                "type": item["question_type"], "abstention": item["question_id"].endswith("_abs"),
                "question": q, "question_date": item["question_date"],
                "gold": str(item["answer"]), "context": text, "context_tokens": used,
                # facts are rewritten, so verbatim evidence matching does not apply
                "evidence_in_context": None, "facts": len(born),
                "retrieval_ms": round(1000 * secs, 2),
            }
            u = {"qid": item["question_id"], "adds": n, "calls": runner.llm_calls,
                 **runner.usage, "usd": runner.cost_usd()}
            with lock:
                with path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                with usage_path.open("a") as f:
                    f.write(json.dumps(u) + "\n")
                spent[0] += u["usd"] or 0
                spent_all = spent0 + spent[0]
                done.add(item["question_id"])
                print(f"  mem0-infer {len(done)}/{len(items)}: {n} adds, {len(born)} facts, "
                      f"${u['usd']} (total ${spent_all:.2f}, {time.perf_counter() - t_start:.0f}s)",
                      file=sys.stderr)
                if max_usd is not None and spent_all >= max_usd:
                    print(f"  spend cap ${max_usd} reached; finishing questions in flight",
                          file=sys.stderr)
                    stop.set()
        finally:
            runner.close()

    spent = [0.0]
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for fut in as_completed([pool.submit(one, x) for x in todo]):
            fut.result()


def _answer_req(r):
    return ANSWER_PROMPT.format(r["context"], r["question_date"], r["question"]), "user", False


def _judge_req(r, ans):
    return get_anscheck_prompt(r["type"], r["question"], r["gold"], ans,
                               abstention=r["abstention"]), "user", False


def answer_and_judge(records, answerer: LLM, judge: LLM, workers=8, batch=False):
    done = [0]
    t0 = time.perf_counter()
    if batch:
        run_batches(records, answerer, judge, _answer_req, _judge_req)

    def one(r):
        ans = answerer(*_answer_req(r))
        verdict = judge(*_judge_req(r, ans))
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"  answered {done[0]}/{len(records)} ({time.perf_counter() - t0:.0f}s)",
                  file=sys.stderr)
        return r | {"answer": ans, "verdict": verdict, "correct": "yes" in verdict.lower()}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, records))


def _mean(xs):
    return round(100 * statistics.fmean(xs), 2) if xs else None


def summarise(rows, contexts_only=False) -> dict:
    out = {}
    for s in dict.fromkeys(r["system"] for r in rows):
        rs = [r for r in rows if r["system"] == s]
        ev = [r["evidence_in_context"] for r in rs if r["evidence_in_context"] is not None]
        d = {"questions": len(rs)}
        if not contexts_only:
            d["accuracy"] = _mean([r["correct"] for r in rs])
            d["by_type"] = {t: _mean([r["correct"] for r in rs
                                      if r["type"] == t and not r["abstention"]]) for t in TYPES}
            d["abstention"] = _mean([r["correct"] for r in rs if r["abstention"]])
        d["evidence_in_context"] = _mean(ev)
        d["avg_context_tokens"] = round(statistics.fmean(r["context_tokens"] for r in rs))
        d["retrieval_ms_p50"] = round(statistics.median(r["retrieval_ms"] for r in rs), 2)
        out[s] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=["contexts", "all"], default="all")
    ap.add_argument("--systems", default="nomem,nomem-search,none")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--embedder", default="potion", choices=["potion", "none"])
    ap.add_argument("--provider", default="openai", choices=["openai", "anthropic", "mock"])
    ap.add_argument("--answer-model")
    ap.add_argument("--judge-model")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="even spread of N questions (quick runs)")
    ap.add_argument("--batch", action="store_true",
                    help="answer and judge through the OpenAI Batch API (half price, slower)")
    ap.add_argument("--llm", default="openai:gpt-4o-mini",
                    help="Mem0's own extraction model for mem0-infer (provider:model)")
    ap.add_argument("--ingest-workers", type=int, default=8,
                    help="mem0-infer: questions ingested in parallel")
    ap.add_argument("--first", type=int,
                    help="mem0-infer: build contexts for only the first N selected questions "
                         "(a pilot); the rest are left for a later run")
    ap.add_argument("--max-usd", type=float,
                    help="mem0-infer: stop starting new questions once extraction spend reaches this")
    args = ap.parse_args()

    systems = [s for s in args.systems.split(",") if s]
    if bad := set(systems) - set(SYSTEMS):
        sys.exit(f"unknown systems: {', '.join(sorted(bad))}")
    if not args.data.exists():
        sys.exit(f"LongMemEval data not found at {args.data}; see benchmarks/README.md")
    RESULTS.mkdir(parents=True, exist_ok=True)
    items = _select(json.loads(args.data.read_text()), args.limit)
    keep = {x["question_id"] for x in items}
    tag = f"b{args.budget}-{args.embedder}" + (f"-l{args.limit}" if args.limit else "")

    records = []
    for s in systems:
        path = RESULTS / f"lme_contexts_{s}_{tag}.jsonl"
        build_contexts(s, items[:args.first] if s == "mem0-infer" and args.first else items,
                       args.budget, args.embedder, path, args.llm, args.ingest_workers, args.max_usd)
        seen = {}
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["qid"] in keep:
                seen[r["qid"]] = r
        missing = [x["question_id"] for x in items if x["question_id"] not in seen]
        if missing:
            print(f"  {s}: {len(missing)} questions have no context yet; "
                  "scoring stops at the contexts stage", file=sys.stderr)
            args.stage = "contexts"
        records += [seen[x["question_id"]] for x in items if x["question_id"] in seen]
    print(f"{len(records)} contexts for {', '.join(systems)}", file=sys.stderr)
    if args.stage == "contexts":
        print(json.dumps(summarise(records, contexts_only=True), indent=2))
        return

    key = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}.get(args.provider)
    if key and not os.environ.get(key):
        sys.exit(f"set {key} (or use --provider mock)")
    default = {"openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5", "mock": "mock"}[args.provider]
    am, jm = args.answer_model or default, args.judge_model or default
    cache = RESULTS / "qa_cache.jsonl"
    answerer = LLM(args.provider, am, cache)
    judge = answerer if jm == am else LLM(args.provider, jm, cache)

    t0 = time.perf_counter()
    rows = answer_and_judge(records, answerer, judge, args.workers, args.batch)
    summary = {
        "benchmark": "longmemeval_s", "provider": args.provider, "answer_model": am,
        "judge_model": jm, "budget": args.budget, "embedder": args.embedder,
        "systems": summarise(rows),
        "llm_usage": {"answer": dict(answerer.usage)}
        | ({"judge": dict(judge.usage)} if judge is not answerer else {}),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    stem = f"lme_qa_{args.provider}_{am}_{tag}"
    (RESULTS / f"{stem}_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (RESULTS / f"{stem}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
