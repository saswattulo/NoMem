"""Check that every place naming NoMem's version agrees, and print it.

nomem-ai (pyproject.toml, nomem/__init__.py), the nomem-mcp launcher
(packages/nomem-mcp/pyproject.toml, including its pin on nomem-ai) and the
MCP Registry entry (server.json) must all carry the same version. Exits 1
and lists the mismatches otherwise. Used by tests and the publish workflow.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _find(path: str, pattern: str) -> list[str]:
    return re.findall(pattern, (ROOT / path).read_text(encoding="utf-8"), re.M)


def versions() -> dict[str, str]:
    """Every version string, keyed by where it was found."""
    found = {
        "pyproject.toml": _find("pyproject.toml", r'^version = "([^"]+)"')[0],
        "nomem/__init__.py": _find("nomem/__init__.py", r'^__version__ = "([^"]+)"')[0],
    }
    mcp = "packages/nomem-mcp/pyproject.toml"
    found[mcp] = _find(mcp, r'^version = "([^"]+)"')[0]
    for i, pin in enumerate(_find(mcp, r'"nomem-ai\[[a-z]+\]==([^"]+)"')):
        found[f"{mcp} pin {i + 1}"] = pin
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    found["server.json"] = server["version"]
    for pkg in server["packages"]:
        found[f"server.json package {pkg['identifier']}"] = pkg["version"]
    return found


def main() -> int:
    found = versions()
    if len(set(found.values())) != 1:
        for where, v in found.items():
            print(f"{v:>10}  {where}", file=sys.stderr)
        print("versions differ: bump them together (docs/releasing.md)", file=sys.stderr)
        return 1
    print(next(iter(found.values())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
