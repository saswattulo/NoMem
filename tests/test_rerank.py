"""Second-pass reranking: blending, depth, failure fallback. Uses a fake
scorer, so no model download; the real cross-encoder is checked only when
the [rerank] extra and the model are available."""
import os
import warnings

import pytest

from nomem import NoMem
from nomem.rerank import CrossEncoderReranker


class FakeReranker(CrossEncoderReranker):
    """CrossEncoderReranker's blending with a word-match scorer."""

    def __init__(self, favourite: str, depth: int = 50, rrf_k: int = 60):
        self.favourite, self.depth, self.rrf_k = favourite, depth, rrf_k
        self.seen = 0

    def scores(self, query, texts):
        self.seen = len(texts)
        return [10.0 if self.favourite in t else 0.0 for t in texts]


class Broken(FakeReranker):
    def scores(self, query, texts):
        raise RuntimeError("model missing")


def _mem(reranker=None):
    mem = NoMem(reranker=reranker)
    mem.add_user("unrelated chatter about lunch plans and the weather")
    mem.add_user("we talked about the garden once, and the target word is zebra, a long aside")
    mem.add_user("more unrelated chatter about a film we watched on the weekend")
    for i in range(30):
        mem.add_user(f"note {i}: the garden needs water and the garden fence is fine")
    return mem


def _pos(hits):
    return next(i for i, h in enumerate(hits) if "zebra" in h.message.content)


def test_reranker_lifts_its_pick():
    before = _pos(_mem().search_hits("garden", 33))
    rr = FakeReranker("zebra")
    after = _pos(_mem(rr).search_hits("garden", 33))
    assert before > 20 and after < before - 5
    hits = _mem(rr).search_hits("garden", 3)
    assert len(hits) == 3 and all(any(r.startswith("rerank") for r in h.reasons) for h in hits)
    assert rr.seen >= 25  # the whole pool up to depth, not just k


def test_depth_limits_what_is_rescored():
    rr = FakeReranker("zebra", depth=5)
    _mem(rr).search_hits("garden", 3)
    assert rr.seen == 5


def test_blend_keeps_strong_first_pass_match():
    # Cross-encoder ranks the first-pass #1 last: the blend keeps it in the top half.
    rr = FakeReranker("zebra")
    from nomem.retrieval import Hit
    from nomem.models import Message
    hits = [Hit(Message("user", "zebra" if i else "plain", id=i), 1.0, [])
            for i in range(10)]
    out = rr.rerank("q", hits)
    assert [h.message.id for h in out].index(0) < 5


def test_broken_reranker_falls_back_to_first_pass():
    base = [m.id for m in _mem().search("garden", 3)]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = [m.id for m in _mem(Broken("zebra")).search("garden", 3)]
    assert len(got) == 3 and len(base) == 3
    assert any("reranker skipped" in str(x.message) for x in w)


def test_build_context_uses_reranker():
    mem = NoMem(max_tokens=60, reranker=FakeReranker("zebra"), guard_memories=False)
    for i in range(40):
        mem.add_user(f"note {i}: the garden needs water and the garden fence is fine today")
    mem.add_user("we talked about the garden once, and the target word is zebra")
    for i in range(10):
        mem.add_user(f"unrelated chatter number {i} about lunch")
    assert "zebra" in mem.build_context(query="garden").text


@pytest.mark.skipif(not os.environ.get("NOMEM_TEST_RERANK_MODEL"),
                    reason="set NOMEM_TEST_RERANK_MODEL=1 to download and run the real model")
def test_real_cross_encoder_prefers_the_answer():
    rr = CrossEncoderReranker()
    s = rr.scores("How often does Mel go running?",
                  ["Mel: Three times a week, usually mornings.", "Mel: I love pizza."])
    assert s[0] > s[1]
