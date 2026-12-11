"""The landing page's "Thirty seconds of NoMem" snippet runs and prints what the page shows."""

import re
from pathlib import Path

INDEX = Path(__file__).resolve().parents[1] / "docs" / "index.md"


def _blocks():
    text = INDEX.read_text(encoding="utf-8")
    section = text.split("## Thirty seconds of NoMem", 1)[1].split("\n## ", 1)[0]
    code = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    shown = re.search(r"```text\n(.*?)```", section, re.S).group(1)
    return code, shown


def test_thirty_seconds_snippet_matches_its_output(capsys):
    code, shown = _blocks()
    ns: dict = {}
    exec(compile(code, str(INDEX), "exec"), ns)
    capsys.readouterr()
    ctx = ns["ctx"]
    assert ctx.tokens_used <= 400
    lines = ctx.text.splitlines()
    for line in shown.splitlines():
        if line.strip() and line.strip() != "...":
            assert line in lines, f"shown on the page but not printed: {line!r}"
