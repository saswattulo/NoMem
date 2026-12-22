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


def test_script_counter_counts_cjk_and_indic_per_character():
    from nomem.tokens import ScriptCounter

    c = ScriptCounter(margin=1.0)
    ja = "東京は日本の首都です" * 95  # 950 characters
    # Real tokenizers use about one token per Japanese character; 4 chars/token
    # counted this as ~240 and let a "1,000-token" context run 2-3x over.
    assert c.count(ja) >= 950
    assert ApproxCounter().count(ja) < 300
    hi = "मैं कल दिल्ली गया था"
    assert c.count(hi) >= len(hi.replace(" ", ""))


def test_script_counter_digits_code_and_margin():
    from nomem.tokens import ScriptCounter

    exact = ScriptCounter(margin=1.0)
    assert exact.count("123456789") == 3
    assert exact.count("Hello world") == 2
    assert exact.count("") == 0
    assert exact.count("{}();") == 3
    assert ScriptCounter().count("word " * 100) == 110  # 10% margin by default
    en = "I went to the gym last Tuesday and then met my sister for lunch."
    assert ApproxCounter().count(en) <= ScriptCounter().count(en) <= 2 * ApproxCounter().count(en)


def test_default_fallback_is_script_aware(monkeypatch):
    import pytest

    from nomem.tokens import ScriptCounter, default_counter

    _broken_tiktoken(monkeypatch, ImportError("no tiktoken"))
    with pytest.warns(UserWarning, match="ScriptCounter"):
        assert isinstance(default_counter(), ScriptCounter)


def test_signature_distinguishes_counter_config():
    assert ApproxCounter(4.0).signature() == ApproxCounter(4.0).signature()
    assert ApproxCounter(4.0).signature() != ApproxCounter(5.0).signature()

    from nomem.tokens import ScriptCounter

    assert ApproxCounter().signature() != ScriptCounter().signature()
    assert ScriptCounter(1.1).signature() == ScriptCounter(1.1).signature()
    assert ScriptCounter(1.1).signature() != ScriptCounter(1.2).signature()


def test_signature_ignores_private_attributes():
    class CharCounter(TokenCounter):
        def __init__(self):
            self._secret = object()  # e.g. a loaded model; not part of the config

        def count(self, text: str) -> int:
            return len(text)

    assert CharCounter().signature() == CharCounter().signature() == "CharCounter()"


def test_openai_counter_signature_reflects_encoding():
    from nomem.tokens import OpenAICounter

    a = OpenAICounter.__new__(OpenAICounter)
    a._enc = type("Enc", (), {"name": "cl100k_base"})()
    b = OpenAICounter.__new__(OpenAICounter)
    b._enc = type("Enc", (), {"name": "o200k_base"})()
    assert a.signature() == a.signature()
    assert a.signature() != b.signature()
