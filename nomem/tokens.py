"""Token counting.

The hard token budget is NoMem's headline feature, so counting is a first
class, pluggable concern. Adapters can inject an exact per-model counter; the
core ships a fast local default.

- :class:`OpenAICounter` — exact and local (via ``tiktoken``).
- :class:`AnthropicCounter` — exact via Anthropic's ``count_tokens`` API.
- :class:`ScriptCounter` — zero-dependency estimate that knows scripts (CJK,
  Indic, Cyrillic, digits, code) and leans high; the fallback default.
- :class:`ApproxCounter` — 4 characters per token, deterministic, ~15% off
  for English and far lower than real counts for other scripts.
"""

from __future__ import annotations

import math
import re
import warnings
from abc import ABC, abstractmethod


class TokenCounter(ABC):
    """Counts tokens for a piece of text or a chat message.

    ``per_message_overhead`` approximates the per-message formatting cost
    (role markers, separators) that a provider adds on top of the raw content.
    """

    per_message_overhead: int = 4

    @abstractmethod
    def count(self, text: str) -> int:
        ...

    def count_message(self, role: str, content: str) -> int:
        return self.count(f"{role}: {content}") + self.per_message_overhead

    def signature(self) -> str:
        """Identifies this counter's class and configuration.

        A cached token count is only safe to reuse if the counter that would
        recompute it today has an equal signature to the one that counted it
        originally; a mismatch (a different class, model, or calibration)
        means the two may not agree on the same text, so the count must be
        treated as stale. The default covers every counter in this module:
        its class name plus every public (non-underscore) instance
        attribute, which is enough unless a subclass keeps its real
        configuration in a private attribute (see :class:`OpenAICounter`).
        """
        bits = ", ".join(f"{k}={v}" for k, v in sorted(vars(self).items()) if not k.startswith("_"))
        return f"{type(self).__name__}({bits})"


class ApproxCounter(TokenCounter):
    """Character-based heuristic. No dependencies, fully deterministic.

    Roughly 4 characters per token for English. Good enough to start; swap in
    an exact counter for anything you actually ship.
    """

    def __init__(self, chars_per_token: float = 4.0):
        self.chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, round(len(text) / self.chars_per_token))


# One alternative per kind of run; the group that matched says how to count it.
_RUN = re.compile(
    r"(?P<latin>[A-Za-z]+)"
    r"|(?P<digits>[0-9]+)"
    r"|(?P<space>\s+)"
    r"|(?P<punct>[!-/:-@\[-`{-~]+)"
    # Han, kana, Hangul, CJK punctuation and full-width forms
    r"|(?P<cjk>[\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef"
    r"\U00020000-\U0003ffff])"
    # Indic scripts, Sinhala, Thai, Lao, Tibetan, Myanmar, Khmer: no spaces
    # inside words in some, and few merges in common tokenizers.
    r"|(?P<brahmic>[\u0900-\u0fff\u1000-\u109f\u1780-\u17ff])"
    r"|(?P<word>[^\W\d_]+)"  # other alphabets: Cyrillic, Greek, accented Latin, Arabic, ...
    r"|(?P<other>.)",  # emoji and other symbols
    re.S,
)


def _run_tokens(kind: str, n: int) -> float:
    if kind == "latin":
        return math.ceil(n / 6)  # most English words up to 6 letters are one token
    if kind == "digits":
        return math.ceil(n / 3)  # tokenizers split numbers into groups of up to 3 digits
    if kind == "space":
        return 0.0 if n < 4 else n / 4  # merged into the next word, unless indentation
    if kind == "punct":
        return math.ceil(n / 2)
    if kind in ("cjk", "brahmic"):
        return float(n)
    if kind == "word":
        return math.ceil(n / 2)
    return 2.0  # an emoji is several bytes, often 2-3 tokens


class ScriptCounter(TokenCounter):
    """Zero-dependency token estimate that knows writing systems.

    :class:`ApproxCounter` assumes 4 characters per token, which holds for
    English but counts 947 Japanese characters as about 240 tokens when real
    tokenizers use roughly one per character. This counter estimates each
    run separately: English words at up to 6 letters per token, digits in groups
    of 3, CJK and Indic characters one each, other alphabets 2 letters per
    token, punctuation and code symbols 2 per token, emoji 2 each. The sum is
    then raised by ``margin`` (10% by default) so a budget it enforces is
    rarely exceeded under a real tokenizer. Use an exact counter when the
    budget must hold for one particular model.
    """

    def __init__(self, margin: float = 1.1):
        if margin <= 0:
            raise ValueError(f"margin must be > 0, got {margin}")
        self.margin = margin

    def count(self, text: str) -> int:
        if not text:
            return 0
        total = sum(_run_tokens(m.lastgroup, m.end() - m.start()) for m in _RUN.finditer(text))
        return max(1, math.ceil(round(total * self.margin, 6)))  # round: 100 * 1.1 is 110.00000000000001


class OpenAICounter(TokenCounter):
    """Exact, local token counts for OpenAI-family models via ``tiktoken``."""

    def __init__(self, model: str = "gpt-4o", encoding: str = "cl100k_base"):
        import tiktoken  # imported lazily so tiktoken stays optional

        try:
            self._enc = tiktoken.encoding_for_model(model)
        except KeyError:
            self._enc = tiktoken.get_encoding(encoding)

    def count(self, text: str) -> int:
        return len(self._enc.encode(text))

    def signature(self) -> str:
        # The model/encoding args aren't kept as attributes (only the loaded
        # encoding is); its name is what actually determines the count.
        return f"OpenAICounter(encoding={self._enc.name})"


class AnthropicCounter(TokenCounter):
    """Exact token counts for Claude models via the Anthropic API.

    Requires the ``anthropic`` SDK and an API key. This makes a network call,
    so prefer it in adapters/offline batch paths rather than a hot loop.
    """

    def __init__(self, model: str = "claude-haiku-4-5-20251001", client=None):
        self.model = model
        self._client = client

    def _get_client(self):
        if self._client is None:
            import anthropic  # imported lazily so anthropic stays optional

            self._client = anthropic.Anthropic()
        return self._client

    def count(self, text: str) -> int:
        resp = self._get_client().messages.count_tokens(
            model=self.model,
            messages=[{"role": "user", "content": text}],
        )
        return resp.input_tokens


def default_counter() -> TokenCounter:
    """Best available zero-config counter.

    Uses ``tiktoken`` when installed and its encoding loads (exact, local);
    otherwise falls back to the estimate :class:`ScriptCounter` and warns.
    ``tiktoken`` downloads its encoding file on first use, so offline it fails
    even when installed; set ``TIKTOKEN_CACHE_DIR`` to a folder holding the
    file to use it without a network.
    """
    try:
        return OpenAICounter()
    except ImportError:
        why = "tiktoken not installed"
    except Exception as e:  # offline, proxy, corrupt cache: never fail start-up
        why = f"tiktoken could not load its encoding ({type(e).__name__})"
    warnings.warn(
        f"{why}; using ScriptCounter (an estimate that leans high). Install nomem[openai] "
        "(offline: set TIKTOKEN_CACHE_DIR to a folder with the encoding file) "
        "or pass an exact TokenCounter for a strict budget.",
        stacklevel=2,
    )
    return ScriptCounter()
