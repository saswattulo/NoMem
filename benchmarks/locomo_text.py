"""How a LoCoMo turn is stored, shared by every LoCoMo harness.

Turns that share a photo carry a BLIP description of it (``blip_caption``).
It is part of what was said: some answers are only in it ("a photo of a
painting of a sunset"). Every system gets it the same way, as
``[attached: ...]`` after the text, as Mem0's and Letta's own LoCoMo harnesses
include it. The ``query`` field (the annotators' stock-photo search, never
seen by the speakers) is not used. Set ``CAPTIONS = False`` (``--no-captions``)
to reproduce runs from before December 2026.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nomem.models import with_captions  # noqa: E402

CAPTIONS = True


def turn_caption(turn: dict):
    """The turn's photo caption, or None (also when captions are off)."""
    return turn.get("blip_caption") if CAPTIONS else None


def turn_text(turn: dict) -> str:
    """``"Speaker: text"`` plus ``[attached: caption]``, as every system stores it."""
    return with_captions(f"{turn['speaker']}: {turn['text']}", turn_caption(turn))
