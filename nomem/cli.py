"""Command line: ``nomem serve`` (HTTP API), ``nomem mcp`` (MCP server),
``nomem inspect`` (a read-only browser UI over one store) and
``nomem keygen`` (a per-tenant API key for ``nomem serve --keys``)."""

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
    p.add_argument("--max-cached", type=int, default=1024,
                   help="most user sessions kept in memory at once (least recently used go first)")
    p.add_argument("--lock-timeout", type=float, default=30.0,
                   help="seconds a request waits for a busy user or store before it gets 503")
    p.add_argument("--no-scrub", action="store_true",
                   help="don't clean deleted text out of the file on delete (faster, less private)")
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
                   help="one admin key for every user: require 'Authorization: Bearer <key>' "
                        "(or set $NOMEM_API_KEY)")
    s.add_argument("--keys", default=os.environ.get("NOMEM_KEYS"),
                   help="JSON key file: one key per client, bound to a tenant and user(s), "
                        "read-write or read-only (see nomem keygen; or set $NOMEM_KEYS)")
    s.add_argument("--max-body", type=int, default=1024 * 1024, help="largest request body in bytes")
    s.add_argument("--request-timeout", type=float, default=30.0,
                   help="seconds a client may take to send a request")
    s.add_argument("--verbose", action="store_true", help="log every request")
    s.add_argument("--allow-insecure", action="store_true",
                   help="serve a non-loopback --host with no --keys/--api-key anyway "
                        "(every caller is then admin)")

    m = sub.add_parser("mcp", help="run the MCP server (stdio by default)")
    _common(m, mcp_default_db)
    m.add_argument("--user-id", default=os.environ.get("NOMEM_USER_ID", "default"))
    m.add_argument("--session-id", default=os.environ.get("NOMEM_SESSION_ID", "default"))
    m.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    m.add_argument("--host", default=None)
    m.add_argument("--port", type=int, default=None)
    m.add_argument("--allow-erase", action="store_true",
                   help="offer the erase_all_memories tool (deletes all of this user's memory)")
    m.add_argument("--allow-forget", action="store_true",
                   help="offer the forget_memory tool (deletes one memory by id)")
    m.add_argument("--api-key", default=os.environ.get("NOMEM_API_KEY"),
                   help="with sse/streamable-http, require 'Authorization: Bearer <key>' "
                        "(or set $NOMEM_API_KEY)")
    m.add_argument("--allow-insecure", action="store_true",
                   help="serve sse/streamable-http on a non-loopback --host with no "
                        "--api-key anyway (every caller gets full access)")

    i = sub.add_parser("inspect", help="browser UI to browse messages, facts and conflicts (read-only)")
    _common(i)
    i.add_argument("--host", default="127.0.0.1")
    i.add_argument("--port", type=int, default=8421)
    i.add_argument("--allow-insecure", action="store_true",
                   help="serve a non-loopback --host anyway (the inspector has no auth at all)")

    k = sub.add_parser("keygen", help="make an API key for nomem serve --keys")
    k.add_argument("--name", required=True, help="a label for the key, shown in provenance")
    k.add_argument("--tenant", help="tenant namespace (A-Z a-z 0-9 _ . -)")
    who = k.add_mutually_exclusive_group()
    who.add_argument("--user", help="the one user this key may act for")
    who.add_argument("--user-prefix", default="", help="users whose id starts with this")
    k.add_argument("--read-only", action="store_true", help="search and context only")
    k.add_argument("--keys", help="append the entry to this key file (created if missing)")

    sub.add_parser("logo", help="print the NoMem logo")

    args = ap.parse_args(argv)
    if args.cmd == "logo":
        from .banner import use_color, wordmark

        print(wordmark(use_color(sys.stdout)))
        return 0
    if args.cmd == "keygen":
        return _keygen(args)

    from .service import MemoryService

    extra = {}
    if args.rerank:
        from .rerank import CrossEncoderReranker

        extra["reranker"] = CrossEncoderReranker()
    args.db = _db_path(args.db)
    service = MemoryService(args.db, max_tokens=args.max_tokens, core=args.core,
                            embedder=args.embedder, scope=args.scope, scrub=not args.no_scrub,
                            max_cached=args.max_cached, lock_timeout=args.lock_timeout, **extra)
    if not args.quiet:
        from .banner import print_banner

        if args.cmd == "serve":
            where = f"HTTP API on http://{args.host}:{args.port}"
        elif args.cmd == "inspect":
            where = f"memory inspector (read-only) on http://{args.host}:{args.port}"
        else:
            where = f"MCP over {args.transport} · user {args.user_id}"
        print_banner([where, f"{_shown(args.db)} · {args.max_tokens}-token budget"])
    from .auth import InsecureBind

    try:
        if args.cmd == "serve":
            from .auth import KeyRing
            from .http_api import serve

            ring = KeyRing.build(args.api_key, args.keys)
            serve(service, args.host, args.port, ring, args.verbose, args.max_body,
                  args.request_timeout, allow_insecure=args.allow_insecure)
        elif args.cmd == "inspect":
            from .inspector import serve as inspect_serve

            inspect_serve(service, args.host, args.port, allow_insecure=args.allow_insecure)
        else:
            from .mcp_server import run

            run(service, args.user_id, args.session_id, args.transport, args.host, args.port,
                args.allow_erase, api_key=args.api_key, allow_forget=args.allow_forget,
                allow_insecure=args.allow_insecure)
    except InsecureBind as e:
        sys.exit(f"error: {e}")
    return 0


def _keygen(args) -> int:
    import json

    from .auth import key_entry, new_key

    secret = new_key()
    entry = key_entry(secret, args.name, args.tenant, args.user, args.user_prefix, args.read_only)
    if args.keys:
        path = os.path.expanduser(args.keys)
        data = {"keys": []}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        data.setdefault("keys", []).append(entry)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"added key {args.name!r} to {path}", file=sys.stderr)
    else:
        print(json.dumps(entry))
    print(f"key (shown once, give it to the client): {secret}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
