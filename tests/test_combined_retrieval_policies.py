"""Interaction between independently opt-in archival allocation and packing."""
from contextlib import closing
from unittest.mock import patch

import pytest

from nomem import ApproxCounter, NoMem
from nomem.embed import HashingEmbedder
from nomem.retrieval import Hit
from nomem.service import MemoryService


@pytest.mark.parametrize("budget,long_best,expected", [
    (1000, False, 300),
    (2000, False, 600),
    (4000, False, 2400),
    (4000, True, 1200),
])
def test_allocation_uses_rank_before_cost_packing(budget, long_best, expected):
    with closing(NoMem(max_tokens=budget, facts_ratio=0, retrieval_top_k="auto",
                       archival_ratio="auto", archival_max_ratio=.6,
                       packing_strategy="cost", counter=ApproxCounter(),
                       embedder=HashingEmbedder(), guard_memories=True)) as mem:
        first = mem.add_user("Museum guide: " +
                             "historical context " * (80 if long_best else 8))
        others = [mem.add_user(f"Museum map {i}: region {i}.") for i in range(4)]
        for i in range(50):
            mem.add_user(f"Recent update {i}: " + "weather and travel plans. " * 18)
        hits = [Hit(first, 1.0, ["keyword#1"])] + [
            Hit(msg, score, ["keyword#1"]) for msg, score in
            zip(others, (.96, .94, .92, .90))
        ]
        # Cost priority is deliberately different from relevance order.
        # In the long-best case, computing allocation after reordering
        # would incorrectly promote the four short hits and expand the cap.
        assert mem._packing_order(hits, [])[0] != first
        with patch.object(mem, "search_hits", return_value=hits) as search:
            ctx = mem.build_context("museum maps")
        search.assert_called_once_with("museum maps", 30 if budget <= 1000 else
                                       50 if budget <= 2000 else 100, scope="session")
        assert f"automatic archival cap={expected} tok" in ctx.explain()
        assert "packing_strategy=cost" in ctx.explain()
        assert ctx.tokens_used <= budget
        assert sum(mem.counter.count_message(m["role"], m["content"])
                   for m in ctx.messages) == ctx.tokens_used
        assert ctx.usage()["retrieved"] <= int(budget * .6)
        retrieved = [e.ref for e in ctx.log if e.action == "retrieved"]
        recent = [e.ref for e in ctx.log if e.action == "added" and e.tier == "working"]
        assert retrieved and retrieved[0] != first.id
        assert not set(retrieved) & set(recent)


def test_combined_service_config_preserves_user_scope():
    with closing(MemoryService(":memory:", max_tokens=4000, retrieval_top_k="auto",
                               archival_ratio="auto", packing_strategy="cost",
                               embedder=HashingEmbedder(), counter=ApproxCounter())) as service:
        service.add("My museum map uses the blue folder.", user_id="a", session_id="old")
        service.add("My museum map uses a private purple folder.", user_id="b", session_id="old")
        ctx = service.context("museum map folder", user_id="a", session_id="new",
                              scope="user", max_tokens=1000, explain=True)
        assert "blue folder" in ctx["text"] and "purple folder" not in ctx["text"]
        assert "automatic archival cap=" in ctx["explain"]
        assert "packing_strategy=cost" in ctx["explain"]
        assert ctx["tokens_used"] <= 1000
