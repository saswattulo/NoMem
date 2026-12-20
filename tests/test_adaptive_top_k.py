"""Budget-aware archival retrieval is opt-in and leaves search unchanged."""
from contextlib import closing
from unittest.mock import patch

import pytest

from nomem import ApproxCounter, NoMem
from nomem.embed import HashingEmbedder
from nomem.service import MemoryService


def memory(**kwargs):
    # Local embedder also lets these tests run on SQLite builds without FTS5.
    return NoMem(counter=ApproxCounter(), embedder=HashingEmbedder(), **kwargs)


@pytest.mark.parametrize("budget,k", [
    (1000, 30), (1001, 50), (2000, 50), (2001, 100), (4000, 100), (16000, 100),
])
def test_auto_selects_depth_and_explains_it(budget, k):
    with closing(memory(max_tokens=budget, retrieval_top_k="auto")) as mem:
        mem.add_user("I collect antique maps.")
        with patch.object(mem, "search_hits", wraps=mem.search_hits) as search:
            ctx = mem.build_context("antique maps", scope="user")
        search.assert_called_once_with("antique maps", k, scope="user")
        assert f"automatic retrieval_top_k={k} (max_tokens={budget})" in ctx.explain()
        assert ctx.tokens_used <= budget
        assert mem.retrieval_top_k == "auto"


def test_auto_matches_fixed_depth_and_recomputes_for_each_budget():
    with closing(memory(retrieval_top_k="auto", guard_memories=True,
                summary_ratio=0.1, core="Remember prior plans.")) as mem:
        for i in range(120):
            mem.add_user(f"Project {i}: a field report from the mountain expedition. "
                         f"Collected sample number {i} at the observation station.",
                         timestamp=1_750_000_000 + i * 60)
        for budget, k in [(4000, 100), (1000, 30), (2000, 50)]:
            mem.max_tokens = budget
            mem.retrieval_top_k = "auto"
            auto = mem.build_context("mountain expedition field report")
            mem.retrieval_top_k = k
            fixed = mem.build_context("mountain expedition field report")
            assert auto.messages == fixed.messages
            assert auto.tokens_used == fixed.tokens_used <= budget
            assert auto.usage() == fixed.usage()


@pytest.mark.parametrize("setting,k", [(None, 30), (7, 7), (0, None)])
def test_fixed_depth_is_not_affected_by_budget(setting, k):
    options = {} if setting is None else {"retrieval_top_k": setting}
    with closing(memory(max_tokens=8000, **options)) as mem:
        mem.add_user("I collect antique maps.")
        with patch.object(mem, "search_hits", wraps=mem.search_hits) as search:
            ctx = mem.build_context("antique maps")
        if k is None:
            search.assert_not_called()
        else:
            search.assert_called_once_with("antique maps", k, scope="session")
        assert "automatic retrieval_top_k" not in ctx.explain()


@pytest.mark.parametrize("setting", [-1, "AUTO", "50", None, 2.5])
def test_invalid_depth_rejected(setting):
    with pytest.raises(ValueError, match="retrieval_top_k"):
        memory(retrieval_top_k=setting)


@pytest.mark.parametrize("query,options", [
    (None, {}), ("maps", {"archival_ratio": 0}),
    ("maps", {"max_tokens": 1}), ("maps", {"max_tokens": 10, "core": "x " * 100}),
])
def test_auto_skips_search_without_archival_budget_or_query(query, options):
    with closing(memory(retrieval_top_k="auto", **options)) as mem:
        with patch.object(mem, "search_hits", wraps=mem.search_hits) as search:
            ctx = mem.build_context(query)
        search.assert_not_called()
        assert "automatic retrieval_top_k" not in ctx.explain()


def test_direct_search_still_uses_its_own_k():
    with closing(memory(max_tokens=4000, retrieval_top_k="auto")) as mem:
        with patch.object(mem.retriever, "search", wraps=mem.retriever.search) as search:
            mem.search("maps")
            mem.search_hits("maps", k=9)
        assert [call.args[1] for call in search.call_args_list] == [5, 9]


def test_service_recomputes_auto_depth_on_request_budget():
    service = MemoryService(":memory:", retrieval_top_k="auto",
                            embedder=HashingEmbedder(), counter=ApproxCounter())
    try:
        service.add("I collect antique maps.")
        for budget, k in [(4000, 100), (1000, 30)]:
            ctx = service.context("antique maps", max_tokens=budget, explain=True)
            assert f"automatic retrieval_top_k={k} (max_tokens={budget})" in ctx["explain"]
            assert ctx["tokens_used"] <= budget
    finally:
        service.close()
