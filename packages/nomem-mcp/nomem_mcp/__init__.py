"""Launcher for NoMem's MCP server: ``uvx nomem-mcp`` (all code is in ``nomem``)."""

from nomem.cli import mcp_main


def main() -> int:
    return mcp_main()


if __name__ == "__main__":
    raise SystemExit(main())
