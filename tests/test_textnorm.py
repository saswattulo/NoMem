import re

from nomem import textnorm as T

OLD_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")


def test_ascii_is_unchanged():
    s = "Caroline: I went to the LGBTQ support-group on 7/8/2023, it's great_stuff!"
    assert T.clean(s) == s
    assert T.fold(s) == s.lower()
    assert T.segment(s) == s
    assert T.words(s) == OLD_WORD.findall(s)
    assert T.flags(s) == []


def test_nfkc_and_case_folding():
    assert T.fold("ＬａｓｔＰａｓｓ") == "lastpass"
    assert T.fold("Straße") == "strasse"
    assert T.fold("ﬁle") == "file"
    # NFD and NFC spellings fold to the same text
    assert T.fold("Málaga") == T.fold("Málaga")


def test_invisible_characters_are_stripped_and_flagged():
    for ch in ("​", "‍", "‮", "⁦", "﻿"):
        s = f"Berl{ch}in"
        assert T.clean(s) == "Berlin"
        assert "hidden-chars" in T.flags(s)


def test_words_keep_combining_marks():
    assert T.words("मुझे क्रिकेट खेलना पसंद है") == ["मुझे", "क्रिकेट", "खेलना", "पसंद", "है"]
    assert T.words("José vive en Málaga") == ["José", "vive", "en", "Málaga"]


def test_unspaced_scripts_split_into_pairs():
    assert T.tokens("東京に住んでいます")[:2] == ["東京", "京に"]
    assert T.tokens("東京") == ["東京"]
    assert T.tokens("猫") == ["猫"]
    assert set(T.tokens("東京")) <= set(T.tokens("私は東京に住んでいます"))
    # a Thai tone mark stays on its letter
    assert all(len(t) >= 2 for t in T.tokens("สวัสดีครับ"))


def test_confusables_only_inside_mixed_words():
    assert T.fold("PаyPal") == "paypal"          # Cyrillic а
    assert "mixed-script" in T.flags("PаyPal")
    assert T.fold("Москва") == "москва"               # real Russian left alone
    assert T.flags("Москва") == []
