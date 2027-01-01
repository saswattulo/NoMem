"""Private, bounded rendered-line memo. Owned by one locked context build."""
from collections import OrderedDict
from sys import getsizeof
from typing import Callable


class RenderMemo:
    """LRU with both entry and accounted-byte bounds.

    Counts referenced key/value objects conservatively per entry, plus a fixed
    mapping overhead allowance. This is not an exact Python heap or RSS cap.
    A single oversized line bypasses the cache. Never cache partial token counts.
    Caller owns the memo exclusively for one synchronous build.
    """
    def __init__(self, max_entries: int = 1024, max_bytes: int = 1024 * 1024):
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("render memo bounds must be positive")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.items: OrderedDict[tuple, tuple[str, int]] = OrderedDict()
        self.bytes = 0

    def get(self, key: tuple, render: Callable[[], str]) -> str:
        if key in self.items:
            value, _ = self.items[key]
            self.items.move_to_end(key)
            return value
        value = render()
        # Include the tuple, strings/other referenced values, the rendered
        # result and an allowance for mapping nodes. Overcount shared strings.
        size = getsizeof(key) + sum(getsizeof(x) for x in key) + getsizeof(value) + 128
        if size > self.max_bytes:
            return value
        while self.items and (len(self.items) >= self.max_entries or self.bytes + size > self.max_bytes):
            _, (_, old) = self.items.popitem(last=False)
            self.bytes -= old
        self.items[key] = value, size
        self.bytes += size
        return value

    def clear(self) -> None:
        self.items.clear()
        self.bytes = 0
