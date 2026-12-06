"""Command line: ``nomem serve`` (HTTP API) and ``nomem mcp`` (MCP server)."""

from __future__ import annotations

import argparse
import os
import re
import sys


MCP_DEFAULT_DB = "~/.nomem/memory.db"


def _common(p: argparse.ArgumentParser, default_db: str = "nomem.db") -> None:
    p.add_argument("--db", default=os.environ.get("NOMEM_DB", default_db),
                   help=f"SQLite file or postgresql:// URL (default: {default_db}, or $NOMEM_DB)")
    p.add_argument("--max-tokens", type=int, default=3000, help="default context budget")
    p.add_argument("--core", default="", help="persona/rules placed first in every context")
    p.add_argument("--embedder", default=os.environ.get("NOMEM_EMBEDDER", "none"),
                   choices=["none", "model2vec", "hashing"],
                   help="optional vector ranker (model2vec needs nomem[embed])")
    p.add_argument("--scope", default=os.environ.get("NOMEM_SCOPE", "session"),
                   choices=["session", "user"],
                   help="what search/recall read by default: this session, or every session "
                        "of the user (cross-session recall); default session, or $NOMEM_SCOPE")
    p.add_argument("--rerank", action="store_true", default=bool(os.environ.get("NOMEM_RERANK")),
                   help="rerank the top 50 matches with a small cross-encoder "
                        "(needs nomem-ai[rerank]; about 200 ms per query), or set $NOMEM_RERANK")
    p.add_argument("--quiet", action="store_true", help="don't print the startup banner")


def _shown(db: str) -> str:
    """``db`` for the banner, with any password in a URL hidden."""
    return re.sub(r"(://[^:/@]*):[^@/]*@", r"\1:***@", db)


def _db_path(path: str) -> str:
    """Expand ``~`` (MCP client configs don't) and create the parent folder."""
    if path == ":memory:" or path.startswith(("postgresql://", "postgres://")):
        return path
    path = os.path.expanduser(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


def mcp_main(argv=None) -> int:
    """``nomem-mcp``: the MCP server, storing memory in ~/.nomem/memory.db by default.

    This is what ``uvx nomem-mcp`` runs (the ``nomem-mcp`` package on PyPI),
    so an MCP client needs no install step and no path in its config.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] != ["--version"]:
        args = ["mcp", *args]
    return main(args, mcp_default_db=MCP_DEFAULT_DB)


def main(argv=None, mcp_default_db: str = "nomem.db") -> int:
    from . import __version__

    ap = argparse.ArgumentParser(prog="nomem", description="NoMem: LLM-free memory for agents.")
    ap.add_argument("--version", action="version", version=f"nomem {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the JSON HTTP API")
    _common(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8420)
    s.add_argument("--api-key", default=os.environ.get("NOMEM_API_KEY"),
                   help="require 'Authorization: Bearer <key>' (or set $NOMEM_API_KEY)")
    s.add_argument("--verbose", action="store_true", help="log every request")

    m = sub.add_parser("mcp", help="run the MCP server (stdio by default)")
    _common(m, mcp_default_db)
    m.add_argument("--user-id", default=os.environ.get("NOMEM_USER_ID", "default"))
    m.add_argument("--session-id", default=os.environ.get("NOMEM_SESSION_ID", "default"))
    m.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    m.add_argument("--host", default=None)
    m.add_argument("--port", type=int, default=None)
    m.add_argument("--allow-erase", action="store_true",
                   help="offer the erase_all_memories tool (deletes all of this user's memory)")

    sub.add_parser("logo", help="print the NoMem logo")

    args = ap.parse_args(argv)
    if args.cmd == "logo":
        from .banner import use_color, wordmark

        print(wordmark(use_color(sys.stdout)))
        return 0

    from .service import MemoryService

    extra = {}
    if args.rerank:
        from .rerank import CrossEncoderReranker

        extra["reranker"] = CrossEncoderReranker()
    args.db = _db_path(args.db)
    service = MemoryService(args.db, max_tokens=args.max_tokens, core=args.core,
                            embedder=args.embedder, scope=args.scope, **extra)
    if not args.quiet:
        from .banner import print_banner

        where = (f"HTTP API on http://{args.host}:{args.port}" if args.cmd == "serve"
                 else f"MCP over {args.transport} · user {args.user_id}")
        print_banner([where, f"{_shown(args.db)} · {args.max_tokens}-token budget"])
    if args.cmd == "serve":
        from .http_api import serve

        if args.host not in ("127.0.0.1", "localhost", "::1") and not args.api_key:
            print("warning: listening beyond localhost with no --api-key", file=sys.stderr)
        serve(service, args.host, args.port, args.api_key, args.verbose)
    else:
        from .mcp_server import run

        run(service, args.user_id, args.session_id, args.transport, args.host, args.port,
            args.allow_erase)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
