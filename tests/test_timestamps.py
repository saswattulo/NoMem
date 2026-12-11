"""add(timestamp=...) rejects values dates can't be computed from, up front."""

import math

import pytest

from nomem import MemoryService, NoMem

NOW_MS = 1_765_400_000_000  # JavaScript Date.now() in December 2026


@pytest.mark.parametrize("ts", [NOW_MS, 1e20, -1e20, math.inf, -math.inf, math.nan])
def test_an_unusable_timestamp_is_rejected_before_anything_is_written(ts):
    mem = NoMem()
    mem.add("user", "first", timestamp=1_750_000_000)
    with pytest.raises(ValueError, match="timestamp"):
        mem.add("user", "I met her yesterday", timestamp=ts)
    mem.add("user", "second", timestamp=1_750_000_001)
    rows = mem.store.conn.execute("SELECT content FROM messages ORDER BY id").fetchall()
    assert [r[0] for r in rows] == ["first", "second"]
    assert mem.store.conn.execute("SELECT COUNT(*) FROM messages_fts").fetchone()[0] == 2


def test_milliseconds_get_a_hint():
    with pytest.raises(ValueError, match="milliseconds"):
        NoMem().add("user", "hello", timestamp=NOW_MS)


@pytest.mark.parametrize("ts", [0, -86400 * 365 * 50, 1_750_000_000, NOW_MS / 1000, 253_000_000_000])
def test_timestamps_in_range_still_work(ts):
    mem = NoMem()
    mem.add("user", "we fly next Friday", timestamp=ts)
    assert "next Friday" in mem.build_context(query="Friday").text


def test_the_service_reports_a_millisecond_timestamp_as_a_bad_request(tmp_path):
    svc = MemoryService(str(tmp_path / "m.db"))
    with pytest.raises(ValueError, match="milliseconds"):
        svc.add("hello", timestamp=NOW_MS)
    assert svc.stats()["messages"] == 0
