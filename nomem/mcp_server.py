"""NoMem as an MCP server (``pip install nomem[mcp]``, then ``nomem mcp``).

Gives any MCP client (Claude Desktop, Claude Code, Cursor, ...) a memory it
can write to and read from. The tools wrap :class:`~nomem.service.MemoryService`;
nothing behind them calls a language model.
"""

from __future__ import annotations

import hmac
import inspect
import json
from typing import Optional

from . import validate as V
from .auth import InsecureBind, is_loopback
from .service import MemoryService

ERASE_CONFIRM = "erase everything"

INSTRUCTIONS = (
    "Long-term memory for this user. Call `remember` with anything worth keeping "
    "(facts, preferences, plans, decisions), verbatim. Before answering a question "
    "that may depend on the past, call `recall` with the question. Memories are "
    "shown with their dates; a [CONFLICT: ...] marker means a later memory changed "
    "an earlier one, so prefer the later one unless the user says otherwise."
)


def _server_class():
    try:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer
        return MCPServer
    except ImportError:
        pass
    try:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP
        return FastMCP
    except ImportError as e:
        raise SystemExit("The MCP server needs the mcp package: pip install 'nomem[mcp]'") from e


def build_server(service: MemoryService, user_id: str = "default", session_id: str = "default",
                 allow_erase: bool = False, allow_forget: bool = False):
    """Create an MCP server exposing NoMem tools for one user and session.

    With ``allow_erase`` it also offers ``erase_all_memories``, which deletes
    everything stored for the user. It is off by default because a model
    calling it by mistake would lose the user's whole memory. With
    ``allow_forget`` it offers ``forget_memory``, which deletes one memory by
    id (scrubbed from the file); off by default for the same reason.

    Memories come back fenced as quoted data with instruction-like lines
    flagged (the service's ``guard_memories``), and the model may store only
    ``user``, ``assistant`` and ``tool`` messages, never ``system`` ones.
    """
    from . import __version__

    cls = _server_class()
    try:  # mcp >= 2 takes the version in the constructor
        mcp = cls("nomem", instructions=INSTRUCTIONS, version=__version__)
    except TypeError:
        mcp = cls("nomem", instructions=INSTRUCTIONS)
        try:
            mcp._mcp_server.version = __version__  # best effort; not all versions expose it
        except AttributeError:
            pass

    @mcp.tool()
    def remember(content: str, role: str = "user", caption: str = "") -> dict:
        """Store a message or fact verbatim in long-term memory.

        Args:
            content: The text to keep, exactly as said.
            role: Who said it: "user" (default), "assistant" or "tool".
            caption: Optional description of an image or file shared with it.
        """
        out = service.add(V.text(content, "content", V.MAX_CONTENT_CHARS, default=""), V.role(role),
                          user_id=user_id, session_id=session_id, caption=caption or None,
                          provenance={"via": "mcp", "tool": "remember"})
        return {"id": out["id"], "stored": True, "conflicts": out["conflicts"], "flags": out["flags"]}

    @mcp.tool()
    def recall(query: str, max_tokens: int = 1500) -> str:
        """Memory relevant to a question, as dated text that fits max_tokens.

        Args:
            query: The question or topic to recall memories for.
            max_tokens: Largest size of the returned text, in tokens.
        """
        return service.context(V.text(query, "query", V.MAX_QUERY_CHARS), user_id=user_id,
                               session_id=session_id,
                               max_tokens=V.integer(max_tokens, "max_tokens", 1, V.MAX_CONTEXT_TOKENS))["text"]

    @mcp.tool()
    def search_memory(query: str, k: int = 5) -> list[dict]:
        """The k best matching memories, with ids, scores and why each matched."""
        return service.search(V.text(query, "query", V.MAX_QUERY_CHARS, required=True),
                              user_id=user_id, session_id=session_id, k=V.integer(k, "k", 1, V.MAX_K))

    @mcp.tool()
    def list_facts(history: bool = False) -> dict:
        """Facts NoMem extracted (location, job, likes ...) and facts pinned with pin_fact.

        Args:
            history: Also include facts that were later replaced.
        """
        return service.facts(user_id=user_id, history=history)

    @mcp.tool()
    def pin_fact(key: str, value: str) -> dict:
        """Pin a durable fact, such as a preferred name, shown in every recall."""
        return service.remember(key, value, user_id=user_id)

    @mcp.tool()
    def list_conflicts() -> list[dict]:
        """Pairs of memories where a newer one changes an older one, with dates."""
        return service.conflicts(user_id=user_id)

    if allow_forget:
        @mcp.tool()
        def forget_memory(message_id: int) -> dict:
            """Permanently delete one stored memory by its id (from search_memory).

            Only call this when the user asks for that memory to be deleted.

            Args:
                message_id: The memory's id.
            """
            out = service.forget([V.integer(message_id, "message_id", 1, 2**63 - 1)],
                                 user_id=user_id, session_id=session_id)
            if not out["deleted"]:
                raise ValueError(f"no memory with id {message_id}")
            return out

    if allow_erase:
        @mcp.tool()
        def erase_all_memories(confirm: str) -> dict:
            """Permanently delete everything stored for this user, in every session.

            Only call this when the user has explicitly asked for all their
            memories to be deleted. It cannot be undone.

            Args:
                confirm: Must be exactly "erase everything".
            """
            if confirm != ERASE_CONFIRM:
                raise ValueError(f'nothing erased: confirm must be exactly "{ERASE_CONFIRM}"')
            return service.erase_user(user_id)

    return mcp


def run(service: MemoryService, user_id: str = "default", session_id: str = "default",
        transport: str = "stdio", host: Optional[str] = None, port: Optional[int] = None,
        allow_erase: bool = False, api_key: Optional[str] = None, allow_forget: bool = False,
        allow_insecure: bool = False) -> None:
    """Run the server. Over ``sse`` or ``streamable-http``, ``api_key``
    requires ``Authorization: Bearer <key>`` on every request, as ``nomem serve`` does.

    Refuses to start over ``sse``/``streamable-http`` on a non-loopback
    ``host`` with no ``api_key`` unless ``allow_insecure=True``.
    """
    server = build_server(service, user_id, session_id, allow_erase, allow_forget)
    if transport != "stdio" and not is_loopback(host or "127.0.0.1") and not api_key and not allow_insecure:
        raise InsecureBind(
            f"refusing to listen on {host!r} with no api_key configured (every caller "
            "would have full access); pass api_key=... or allow_insecure=True")
    if transport != "stdio" and api_key:
        return _run_http(server, transport, host, port, api_key)
    kwargs = {}
    if transport != "stdio":
        if host:
            kwargs["host"] = host
        if port:
            kwargs["port"] = port
    try:
        server.run(transport=transport, **kwargs)
    except TypeError:
        if transport != "stdio":  # older SDKs take host/port in the constructor
            server.settings.host = host or server.settings.host
            server.settings.port = port or server.settings.port
        server.run(transport=transport)


def http_app(server, transport: str, api_key: str, host: Optional[str] = None):
    """The server's ASGI app for ``transport``, wrapped in a bearer-key check."""
    make = server.sse_app if transport == "sse" else server.streamable_http_app
    kwargs = {"host": host} if host and "host" in inspect.signature(make).parameters else {}
    return BearerAuth(make(**kwargs), api_key)


def _run_http(server, transport: str, host: Optional[str], port: Optional[int], api_key: str) -> None:
    import uvicorn

    settings = getattr(server, "settings", None)
    host = host or getattr(settings, "host", None) or "127.0.0.1"
    port = port or getattr(settings, "port", None) or 8000
    uvicorn.run(http_app(server, transport, api_key, host), host=host, port=port, log_level="warning")


class BearerAuth:
    """ASGI middleware: 401 unless ``Authorization: Bearer <key>`` matches."""

    def __init__(self, app, api_key: str):
        self.app, self.expected = app, f"Bearer {api_key}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":  # not used by MCP; refuse rather than pass through
            return await send({"type": "websocket.close", "code": 1008})
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        got = dict(scope.get("headers") or []).get(b"authorization", b"")
        if hmac.compare_digest(got, self.expected):
            return await self.app(scope, receive, send)
        body = json.dumps({"error": "missing or wrong bearer token", "code": "unauthorized"}).encode()
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode()),
                                (b"www-authenticate", b"Bearer")]})
        await send({"type": "http.response.body", "body": body})
