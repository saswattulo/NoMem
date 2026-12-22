"""NoMem.deep_retrieval() is an opt-in preset; the regular constructor is unchanged."""
from contextlib import closing

from nomem import ApproxCounter, NoMem, RetrievalConfig
from nomem.embed import HashingEmbedder


def test_deep_retrieval_sets_depth_pool_and_auto_allocation():
    with closing(NoMem.deep_retrieval(counter=ApproxCounter(), embedder=HashingEmbedder())) as mem:
        assert mem.max_tokens == 4000
        assert mem.retrieval_top_k == 200
        assert mem.archival_ratio == "auto"
        assert mem.retriever.config.pool == 200


def test_deep_retrieval_overrides_are_respected():
    with closing(NoMem.deep_retrieval(
        max_tokens=8000, counter=ApproxCounter(), embedder=HashingEmbedder(),
        retrieval_top_k=50, retrieval=RetrievalConfig(pool=75), archival_ratio=0.5,
    )) as mem:
        assert mem.max_tokens == 8000
        assert mem.retrieval_top_k == 50
        assert mem.archival_ratio == 0.5
        assert mem.retriever.config.pool == 75


def test_deep_retrieval_leaves_plain_constructor_defaults_alone():
    with closing(NoMem(counter=ApproxCounter(), embedder=HashingEmbedder())) as mem:
        assert mem.retrieval_top_k == 30
        assert mem.archival_ratio == 0.3
        assert mem.retriever.config.pool == 100
