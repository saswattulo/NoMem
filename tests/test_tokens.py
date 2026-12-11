from nomem.tokens import ApproxCounter, TokenCounter


def test_approx_counter_is_deterministic():
    c = ApproxCounter()
    assert c.count("hello world") == c.count("hello world")
    assert c.count("") == 0
    # ~4 chars/token
    assert c.count("a" * 40) == 10


def test_count_message_adds_overhead():
    c = ApproxCounter()
    raw = c.count("user: hi")
    assert c.count_message("user", "hi") == raw + c.per_message_overhead


def test_custom_counter_subclass():
    class CharCounter(TokenCounter):
        per_message_overhead = 0

        def count(self, text: str) -> int:
            return len(text)

    c = CharCounter()
    assert c.count("abcd") == 4
    assert c.count_message("user", "hi") == len("user: hi")


def _broken_tiktoken(monkeypatch, exc):
    import sys
    import types

    def fail(*a, **k):
        raise exc

    fake = types.SimpleNamespace(encoding_for_model=fail, get_encoding=fail)
    monkeypatch.setitem(sys.modules, "tiktoken", types.ModuleType("tiktoken"))
    for k, v in vars(fake).items():
        setattr(sys.modules["tiktoken"], k, v)


def test_default_counter_survives_offline_tiktoken(monkeypatch):
    # tiktoken installed, but its encoding file can't be downloaded.
    import pytest

    from nomem import NoMem
    from nomem.tokens import default_counter

    _broken_tiktoken(monkeypatch, ConnectionError("Tunnel connection failed: 403"))
    with pytest.warns(UserWarning, match="could not load its encoding"):
        c = default_counter()
    assert c.count("hello world") > 0
    with pytest.warns(UserWarning):
        mem = NoMem(100)
    mem.add_user("hi")
    assert mem.build_context().messages
