"""Unicode-correct text normalisation and word splitting, with no model.

NoMem stores every message verbatim and shows it as written. What it
*indexes and hashes* goes through this module first, so the same words match
however they were typed:

- :func:`clean`       NFKC (fullwidth ``ＬａｓｔＰａｓｓ`` -> ``LastPass``, ``ﬁ`` -> ``fi``)
  and zero-width / bidirectional control characters removed. Case is kept,
  because entity rules read capitals.
- :func:`fold`        :func:`clean`, look-alike letters inside mixed-script words
  mapped to Latin (``PаyPal`` with a Cyrillic ``а`` -> ``PayPal``), then
  Unicode case folding (``Straße`` -> ``strasse``).
- :func:`words`       letters and digits of any script, combining marks
  included, so Hindi ``क्रिकेट`` stays one word instead of falling apart at
  its vowel signs.
- :func:`segment`     scripts written without spaces (Chinese, Japanese, Thai,
  Lao, Khmer, Myanmar) split into overlapping character pairs, so a query for
  ``東京`` finds ``東京に住んでいます``.
- :func:`index_text`  what keyword search indexes and queries: ``segment(fold(text))``.
- :func:`flags`       ``hidden-chars`` (zero-width or bidi controls, used to
  hide text from a human reader: Boucher and Anderson, "Trojan Source") and
  ``mixed-script`` (a word mixing Latin with Cyrillic or Greek look-alikes).

Every function is the identity, or plain lower-casing for :func:`fold`, on
ASCII text, so English results do not change.

References: Unicode UAX #15 (normalisation forms), UAX #29 (text
segmentation), UTS #39 (confusables).
"""

from __future__ import annotations

import re
import sys
import unicodedata


def char_class(pred, hi: int) -> str:
    """A regex character-class body for every code point below ``hi`` where ``pred`` holds."""
    out, start, prev = [], None, None
    for cp in range(hi):
        if pred(chr(cp)):
            if start is None:
                start = cp
            prev = cp
        elif start is not None:
            out.append(_span(start, prev))
            start = None
    if start is not None:
        out.append(_span(start, prev))
    return "".join(out)


def _span(a: int, b: int) -> str:
    return re.escape(chr(a)) if a == b else f"{re.escape(chr(a))}-{re.escape(chr(b))}"


# Combining marks (Unicode categories Mn, Mc, Me): Indic vowel signs and
# viramas, Arabic and Hebrew points, Thai tone marks, combining accents.
# Python's ``\w`` leaves most of them out, which split "क्रिकेट" into "क",
# "र", "क", "ट". Built once at import (about 20 ms).
MARKS = char_class(lambda c: unicodedata.category(c)[0] == "M", min(sys.maxunicode + 1, 0x30000))

# A word: starts with a letter or digit of any script, then letters, digits,
# combining marks, apostrophes and hyphens. On ASCII this is exactly the old
# ``[A-Za-z0-9][A-Za-z0-9'\-]*``.
WORD = re.compile(rf"[^\W_](?:[^\W_]|[{MARKS}'\-])*")
# Letters, digits and marks only: how SQLite FTS5 (``unicode61``, categories
# ``L* N* Co M*``) splits text into tokens.
TOKEN = re.compile(rf"(?:[^\W_]|[{MARKS}])+")

# Zero-width characters and bidirectional controls: they change how text
# looks or reads without adding a visible letter.
_INVISIBLE = re.compile("[­᠎​-‏‪-‮⁠-⁤⁦-⁩﻿]")

# Scripts written without spaces between words.
_UNSPACED = (
    "฀-๿"        # Thai
    "຀-໿"        # Lao
    "က-႟"        # Myanmar
    "ក-៿"        # Khmer
    "々〇"         # 々 〇
    "぀-ゟ"        # Hiragana
    "゠-ヿ"        # Katakana
    "ㇰ-ㇿ"        # Katakana extensions
    "㐀-䶿"        # CJK extension A
    "一-鿿"        # CJK unified ideographs
    "豈-﫿"        # CJK compatibility ideographs
    "\U00020000-\U0003134f"  # CJK extensions B-G
)
_UNSPACED_RUN = re.compile(f"[{_UNSPACED}][{_UNSPACED}{MARKS}]*")

# Cyrillic and Greek letters drawn like Latin ones (a subset of UTS #39
# confusables). Applied only inside words that also contain Latin letters,
# so Russian or Greek text is left alone.
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ӏ": "l", "ԛ": "q", "ԝ": "w",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ј": "J", "Ѕ": "S",
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k", "τ": "t",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
    "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
})
_LOOKALIKE = re.compile("[" + "".join(re.escape(c) for c in map(chr, _CONFUSABLES)) + "]")
_LATIN = re.compile("[A-Za-zÀ-ɏ]")


def strip_invisible(text: str) -> str:
    """``text`` without zero-width characters or bidirectional controls."""
    return _INVISIBLE.sub("", text)


def has_invisible(text: str) -> bool:
    return _INVISIBLE.search(text) is not None


def clean(text: str) -> str:
    """NFKC, then zero-width and bidi controls removed. Case is kept."""
    if text.isascii():
        return text
    return strip_invisible(unicodedata.normalize("NFKC", text))


def _mixed(word: str) -> bool:
    return _LOOKALIKE.search(word) is not None and _LATIN.search(word) is not None


def deconfuse(text: str) -> str:
    """Map Cyrillic/Greek look-alikes to Latin inside words that mix them with Latin."""
    if text.isascii() or not _LOOKALIKE.search(text):
        return text
    return WORD.sub(lambda m: m.group().translate(_CONFUSABLES) if _mixed(m.group()) else m.group(), text)


def fold(text: str) -> str:
    """:func:`clean`, look-alikes mapped (:func:`deconfuse`), then case-folded."""
    if text.isascii():
        return text.lower()
    return deconfuse(clean(text)).casefold()


def words(text: str) -> list[str]:
    """Words of any script, as written (see :data:`WORD`)."""
    return WORD.findall(text)


def _pairs(run: str) -> str:
    # Overlapping character pairs; a combining mark stays on its letter.
    chars = re.findall(rf".[{MARKS}]*", run)
    if len(chars) < 2:
        return f" {run} "
    return " " + " ".join(chars[i] + chars[i + 1] for i in range(len(chars) - 1)) + " "


def segment(text: str) -> str:
    """Runs of unspaced scripts replaced by their overlapping character pairs."""
    if text.isascii():
        return text
    return _UNSPACED_RUN.sub(lambda m: _pairs(m.group()), text)


def index_text(text: str) -> str:
    """The form keyword search indexes and queries: ``segment(fold(text))``."""
    return segment(fold(text))


def tokens(text: str) -> list[str]:
    """Search tokens of ``text``: :func:`index_text` split as FTS5 splits it."""
    return TOKEN.findall(index_text(text))


def flags(text: str) -> list[str]:
    """Warnings about how ``text`` was written: ``hidden-chars``, ``mixed-script``."""
    if text.isascii():
        return []
    out = []
    if has_invisible(text):
        out.append("hidden-chars")
    norm = clean(text)
    if _LOOKALIKE.search(norm) and any(_mixed(w) for w in WORD.findall(norm)):
        out.append("mixed-script")
    return out
