"""The opt-in archive reservation uses retrieved evidence, not a model."""
from contextlib import closing
from unittest.mock import patch

import pytest

from nomem import ApproxCounter, NoMem
from nomem.embed import HashingEmbedder
from nomem.retrieval import Hit
from nomem.service import MemoryService


def memory(**kwargs):
    return NoMem(counter=ApproxCounter(), embedder=HashingEmbedder(),
                 facts_ratio=0, **kwargs)


def setup_history(mem, *, long=False, indirect=False, recent_first=False):
    # Older archival hits and a contiguous recent window of filler turns.
    old = [mem.add_user(f"Old museum exhibit {i}: antique map from region {i}." +
                        (" Long description of the collection." * 30 if long else ""))
           for i in range(5)]
    recent = [mem.add_user(f"Recent conversation {i}: " + "weather and plans. " * 23)
              for i in range(50)]
    reason = "near#1" if indirect else "keyword#1"
    hits = [Hit(msg, 1.0 / (i + 1), [reason]) for i, msg in enumerate(old)]
    if recent_first:
        hits[0] = Hit(recent[-1], 1.0, ["keyword#1"])
    return hits


def allocation(ctx):
    import re
    detail = next(e.detail for e in ctx.log if e.detail.startswith("automatic archival cap="))
    match = re.search(r"cap=(\d+) tok \(base=(\d+), max=(\d+);", detail)
    return tuple(map(int, match.groups()))


@pytest.mark.parametrize("budget,maximum,expected", [
    (1000, 0.9, (300, 300, 900)),
    (2000, 0.9, (600, 600, 1800)),
    (4000, 0.9, (3600, 1200, 3600)),
    (4000, 0.6, (2400, 1200, 2400)),
    (4000, 0.2, (800, 800, 800)),
])
def test_auto_allocation_uses_remaining_budget_and_respects_maximum(budget, maximum, expected):
    with closing(memory(max_tokens=budget, archival_ratio="auto",
                        archival_max_ratio=maximum, retrieval_top_k="auto")) as mem:
        hits = setup_history(mem)
        with patch.object(mem, "search_hits", return_value=hits) as search:
            ctx = mem.build_context("museum maps", scope="user")
        assert allocation(ctx) == expected
        assert ctx.tokens_used <= budget
        search.assert_called_once_with("museum maps", 30 if budget <= 1000 else 50 if budget <= 2000 else 100,
                                       scope="user")


@pytest.mark.parametrize("options", [
    {"long": True}, {"indirect": True}, {"recent_first": True},
])
def test_conservative_policy_keeps_base_for_long_indirect_or_recent_led_hits(options):
    with closing(memory(max_tokens=4000, archival_ratio="auto")) as mem:
        hits = setup_history(mem, **options)
        with patch.object(mem, "search_hits", return_value=hits):
            ctx = mem.build_context("museum maps")
        assert allocation(ctx) == (1200, 1200, 3600)


def test_auto_and_fixed_match_at_small_budget_and_recompute_when_changed():
    with closing(memory(max_tokens=1000, archival_ratio="auto",
                        retrieval_top_k="auto", guard_memories=True,
                        core="You are a helpful museum guide.", summary_ratio=0.1)) as mem:
        hits = setup_history(mem)
        with patch.object(mem, "search_hits", return_value=hits):
            auto = mem.build_context("museum maps")
            mem.archival_ratio = 0.3
            fixed = mem.build_context("museum maps")
            assert auto.messages == fixed.messages
            assert auto.tokens_used == fixed.tokens_used <= 1000
            assert auto.usage() == fixed.usage()
            mem.archival_ratio = "auto"
            mem.max_tokens = 4000
            expanded = mem.build_context("museum maps")
        chosen, base, maximum = allocation(expanded)
        assert base < chosen == maximum < 3600  # core and summary already reserved
        assert expanded.tokens_used <= 4000
        retrieved = {e.ref for e in expanded.log if e.action == "retrieved"}
        working = {e.ref for e in expanded.log if e.action == "added"}
        assert not retrieved & working


@pytest.mark.parametrize("kwargs", [
    {"archival_max_ratio": 0}, {"retrieval_top_k": 0},
])
def test_auto_respects_disabled_retrieval(kwargs):
    with closing(memory(max_tokens=4000, archival_ratio="auto", **kwargs)) as mem:
        with patch.object(mem, "search_hits") as search:
            mem.build_context("museum maps")
        search.assert_not_called()


def test_no_query_and_no_hits_are_safe():
    with closing(memory(max_tokens=4000, archival_ratio="auto")) as mem:
        mem.add_user("Hello")
        with patch.object(mem, "search_hits", return_value=[]) as search:
            plain = mem.build_context()
            search.assert_not_called()
            miss = mem.build_context("unknown")
        assert plain.messages == miss.messages
        assert allocation(miss) == (1200, 1200, 3600)


@pytest.mark.parametrize("value", [-0.1, 1.1, "AUTO", "0.5", None])
def test_invalid_ratio_rejected(value):
    with pytest.raises(ValueError, match="archival_ratio"):
        memory(archival_ratio=value)


def test_service_accepts_auto_configuration():
    with closing(MemoryService(":memory:", max_tokens=4000, archival_ratio="auto",
                       embedder=HashingEmbedder(), counter=ApproxCounter())) as service:
        service.add("I collect historic maps.")
        ctx = service.context("maps", max_tokens=1000, explain=True)
        assert "automatic archival cap=" in ctx["explain"]
        assert ctx["tokens_used"] <= 1000
