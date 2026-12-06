"""``add(caption=...)``: text that stands for an attached image or file."""
import sqlite3

import pytest

from nomem import MemoryService, NoMem
from nomem.models import with_captions


def _fts():
    try:
        sqlite3.connect(":memory:").execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        return True
    except sqlite3.OperationalError:
        return False


def test_with_captions_formats_and_skips_empty():
    assert with_captions("hi", None) == "hi"
    assert with_captions("hi", "a cat") == "hi [attached: a cat]"
    assert with_captions("hi", ["a cat", "", " a dog "]) == "hi [attached: a cat] [attached: a dog]"
    assert with_captions("", "a cat") == "[attached: a cat]"


def test_caption_is_stored_with_the_message_and_in_metadata():
    mem = NoMem()
    m = mem.add("user", "Here's something I just finished.", caption="a photo of a painting of a sunset")
    assert m.content == "Here's something I just finished. [attached: a photo of a painting of a sunset]"
    assert m.metadata["captions"] == ["a photo of a painting of a sunset"]


@pytest.mark.skipif(not _fts(), reason="FTS5 not available")
def test_a_caption_makes_the_message_findable():
    mem = NoMem()
    m = mem.add("user", "I've been busy painting, here's something I just finished.",
                caption="a photo of a painting of a sunset on a small easel")
    mem.add("user", "We went hiking last weekend.")
    assert mem.search("sunset", 1)[0].id == m.id
    assert "sunset" in mem.build_context(query="what did I paint? a sunset?").text


def test_service_accepts_a_caption_and_a_caption_only_message():
    svc = MemoryService(":memory:")
    out = svc.add("look at this", caption="a photo of a red bicycle")
    assert "[attached: a photo of a red bicycle]" in out["content"]
    out = svc.add("", caption=["a screenshot of an error"])
    assert out["content"] == "[attached: a screenshot of an error]"
    with pytest.raises(ValueError):
        svc.add("")
    with pytest.raises(ValueError):
        svc.add("x", caption=3)
    many = svc.add_many([{"role": "user", "content": "pic", "caption": "a beach"}])
    assert many[0]["content"].endswith("[attached: a beach]")
