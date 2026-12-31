"""A small JSON HTTP API for NoMem, built on the standard library only.

Run it with ``nomem serve`` (see ``nomem serve --help``). Endpoints, all JSON:

======  ========================  ============================================
Method  Path                      What it does
======  ========================  ============================================
GET     /health                   ``{"status": "ok"|"degraded", "lock": ...}``
POST    /v1/messages              Store one message, or ``{"messages": [...]}``
DELETE  /v1/messages/{id}         Delete one of the user's messages (scrubbed)
POST    /v1/context               Build a token-budgeted context
POST    /v1/search                Ranked search with scores and reasons
GET     /v1/facts                 Current facts (``?history=true`` for all)
POST    /v1/facts                 Pin a fact: ``{"key", "value"}``
GET     /v1/conflicts             Memories that a newer one may contradict
GET     /v1/stats                 Message count for a user and session
DELETE  /v1/users/{user_id}       Erase everything stored for that user
======  ========================  ============================================

Every request may carry ``user_id`` and ``session_id`` (in the JSON body, or
the query string for GET and DELETE). ``/v1/context`` and ``/v1/search`` also
take ``scope``: ``"session"`` or ``"user"`` (search every session of the user;
the server's ``--scope`` is the default).

Auth: ``--keys FILE`` gives each client its own key, bound to a tenant and a
user or user prefix, read-write or read-only (see :mod:`nomem.auth`); a key
can never reach another tenant's users. ``--api-key`` / ``NOMEM_API_KEY``
alone is one admin key for every user, as before. Clients may store roles
``user``, ``assistant`` and ``tool``; ``system`` is refused.

Errors are ``{"error": message, "code": code}`` (plus ``"field"`` for bad
input): ``invalid_input`` 400, ``unauthorized`` 401, ``forbidden`` 403,
``not_found`` 404, ``too_large`` 413, ``busy`` 503, ``internal`` 500.
There is no LLM behind any endpoint.
"""

from __future__ import annotations

import json
import logging
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional, Union
from urllib.parse import parse_qs, unquote, urlparse

from . import validate as V
from .auth import ADMIN, ApiKey, Forbidden, InsecureBind, KeyRing, is_loopback
from .service import MemoryService, ServiceBusy

MAX_BODY = 1024 * 1024  # 1 MB; --max-body to change
REQUEST_TIMEOUT = 30.0  # seconds a client may take to send its request
log = logging.getLogger("nomem.http")


class _Error(Exception):
    def __init__(self, status: int, code: str, message: str, field: Optional[str] = None):
        super().__init__(message)
        self.status, self.code, self.message, self.field = status, code, message, field

    def payload(self) -> dict:
        out = {"error": self.message, "code": self.code}
        if self.field:
            out["field"] = self.field
        return out


class _Request:
    """One parsed request: who is calling, and the checked ids."""

    def __init__(self, key: ApiKey, data: dict, path: str):
        self.key, self.data, self.path = key, data, path
        self.user = V.ident(data.get("user_id"), "user_id")
        self.session = V.ident(data.get("session_id"), "session_id") or "default"

    def store_user(self, write: bool = False) -> str:
        return self.key.store_user(self.user, write=write)

    def shown_user(self) -> str:
        return self.user or self.key.user or "default"

    def provenance(self, via: str = "http") -> dict:
        return {"via": via, "key": self.key.name}


# -- routes --------------------------------------------------------------

def _add_messages(svc: MemoryService, r: _Request):
    user = r.store_user(write=True)
    if "messages" in r.data:
        msgs = r.data["messages"]
        if not isinstance(msgs, list) or len(msgs) > V.MAX_BATCH:
            raise V.InvalidInput("messages", f"must be a list of at most {V.MAX_BATCH} messages")
        checked = [V.message(m) for m in msgs]
        return 201, {"messages": svc.add_many(checked, user_id=user, session_id=r.session,
                                              provenance=r.provenance())}
    m = V.message(r.data)
    return 201, svc.add(m["content"], m["role"], user_id=user, session_id=r.session,
                        timestamp=m["timestamp"], metadata=m["metadata"], caption=m["caption"],
                        provenance=r.provenance())


def _context(svc: MemoryService, r: _Request):
    d = r.data
    return 200, svc.context(
        V.text(d.get("query"), "query", V.MAX_QUERY_CHARS), user_id=r.store_user(),
        session_id=r.session, max_tokens=V.integer(d.get("max_tokens"), "max_tokens", 1, V.MAX_CONTEXT_TOKENS),
        explain=V.flag(d.get("explain"), "explain"), scope=V.choice(d.get("scope"), "scope", ("session", "user")))


def _search(svc: MemoryService, r: _Request):
    d = r.data
    query = V.text(d.get("query") or d.get("q"), "query", V.MAX_QUERY_CHARS, required=True)
    hits = svc.search(query, user_id=r.store_user(), session_id=r.session,
                      k=V.integer(d.get("k"), "k", 1, V.MAX_K, 5),
                      scope=V.choice(d.get("scope"), "scope", ("session", "user")))
    return 200, {"hits": hits}


def _facts(svc: MemoryService, r: _Request):
    return 200, svc.facts(user_id=r.store_user(), history=V.flag(r.data.get("history"), "history"))


def _pin(svc: MemoryService, r: _Request):
    key = V.text(r.data.get("key"), "key", 200, required=True)
    value = V.text(r.data.get("value"), "value", 10_000, required=True)
    return 201, svc.remember(key, value, user_id=r.store_user(write=True))


def _conflicts(svc: MemoryService, r: _Request):
    return 200, {"conflicts": svc.conflicts(user_id=r.store_user())}


def _stats(svc: MemoryService, r: _Request):
    out = svc.stats(user_id=r.store_user(), session_id=r.session)
    return 200, out | {"user_id": r.shown_user()}


def _erase_user(svc: MemoryService, r: _Request):
    target = _tail(r.path, "/v1/users/")
    if r.user and r.user != target:
        raise V.InvalidInput("user_id", "does not match the user in the path")
    r.user = target
    return 200, svc.erase_user(r.store_user(write=True))


def _forget_message(svc: MemoryService, r: _Request):
    mid = V.integer(_tail(r.path, "/v1/messages/"), "id", 1, 2**63 - 1)
    out = svc.forget([mid], user_id=r.store_user(write=True), session_id=r.session)
    if not out["deleted"]:
        raise _Error(404, "not_found", f"no message {mid} for this user")
    return 200, out


def _tail(path: str, prefix: str) -> str:
    """The one path segment after ``prefix`` (percent-decoded)."""
    rest = unquote(path[len(prefix):])
    if not rest or "/" in rest:
        raise _Error(404, "not_found", f"no route for {path}")
    return rest


ROUTES: dict[tuple[str, str], Callable] = {
    ("POST", "/v1/messages"): _add_messages,
    ("POST", "/v1/context"): _context,
    ("POST", "/v1/search"): _search,
    ("GET", "/v1/search"): _search,
    ("GET", "/v1/facts"): _facts,
    ("POST", "/v1/facts"): _pin,
    ("GET", "/v1/conflicts"): _conflicts,
    ("GET", "/v1/stats"): _stats,
}
PREFIX_ROUTES = (("DELETE", "/v1/users/", _erase_user), ("DELETE", "/v1/messages/", _forget_message))


def _route(method: str, path: str) -> Callable:
    fn = ROUTES.get((method, path))
    if fn is not None:
        return fn
    for m, prefix, fn in PREFIX_ROUTES:
        if method == m and path.startswith(prefix):
            return fn
    raise _Error(404, "not_found", f"no route for {method} {path}")


def _keyring(keys: Union[None, str, KeyRing]) -> KeyRing:
    if isinstance(keys, KeyRing):
        return keys
    return KeyRing.build(api_key=keys)


def make_handler(service: MemoryService, api_key: Union[None, str, KeyRing] = None, version: str = "",
                 max_body: int = MAX_BODY, timeout: float = REQUEST_TIMEOUT):
    """Build a request handler class bound to ``service``.

    ``api_key`` is one admin key (a string) or a :class:`~nomem.auth.KeyRing`;
    with neither, every caller is admin (fine on localhost only).
    """
    ring = _keyring(api_key)

    class Handler(BaseHTTPRequestHandler):
        server_version = f"nomem/{version}"
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(timeout)  # a slow or stalled client can't hold a thread

        def log_message(self, fmt, *args):  # quieter default logging
            if getattr(self.server, "verbose", False):
                super().log_message(fmt, *args)

        # -- plumbing ----------------------------------------------------

        def _send(self, status: int, payload, headers: Optional[dict] = None) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _key(self) -> ApiKey:
            if not ring:
                return ADMIN
            got = self.headers.get("Authorization", "")
            key = ring.lookup(got[7:]) if got.startswith("Bearer ") else None
            if key is None:
                raise _Error(401, "unauthorized", "missing or wrong bearer token")
            return key

        def _body(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise _Error(400, "invalid_input", "bad Content-Length")
            if n > max_body:
                self.close_connection = True  # don't read it
                raise _Error(413, "too_large", f"request body over {max_body} bytes")
            if n <= 0:
                return {}
            try:
                data = json.loads(self.rfile.read(n))
            except (ValueError, UnicodeDecodeError):
                raise _Error(400, "invalid_input", "body must be JSON")
            if not isinstance(data, dict):
                raise _Error(400, "invalid_input", "body must be a JSON object")
            return data

        def _handle(self, method: str):
            url = urlparse(self.path)
            path = url.path.rstrip("/") or "/"
            if path == "/health" and method == "GET":
                return 200, {"version": version} | service.health()
            key = self._key()
            fn = _route(method, path if method != "DELETE" else url.path)
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            data = query | self._body() if method == "POST" else query
            return fn(service, _Request(key, data, url.path))

        def _dispatch(self, method: str) -> None:
            try:
                status, payload = self._handle(method)
                return self._send(status, payload)
            except _Error as e:
                return self._send(e.status, e.payload())
            except V.InvalidInput as e:
                return self._send(400, {"error": str(e), "code": "invalid_input", "field": e.field})
            except Forbidden as e:
                return self._send(403, {"error": str(e), "code": "forbidden"})
            except ServiceBusy as e:
                return self._send(503, {"error": str(e), "code": "busy"}, {"Retry-After": "1"})
            except ValueError as e:  # the service's own checks
                return self._send(400, {"error": str(e), "code": "invalid_input"})
            except (socket.timeout, ConnectionError):
                self.close_connection = True
            except Exception:  # pragma: no cover - last resort; details go to the log only
                log.exception("unhandled error on %s %s", method, self.path)
                return self._send(500, {"error": "internal error", "code": "internal"})

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_DELETE(self):
            self._dispatch("DELETE")

    return Handler


def serve(service: MemoryService, host: str = "127.0.0.1", port: int = 8420,
          api_key: Union[None, str, KeyRing] = None, verbose: bool = False,
          max_body: int = MAX_BODY, timeout: float = REQUEST_TIMEOUT,
          allow_insecure: bool = False) -> None:
    """Serve ``service`` until interrupted.

    Refuses to start on a non-loopback ``host`` with no key configured
    (every caller would be admin) unless ``allow_insecure=True``: pass it,
    or an ``api_key``/``KeyRing``, to serve beyond localhost deliberately.
    """
    from . import __version__

    ring = _keyring(api_key)
    if not is_loopback(host) and not ring and not allow_insecure:
        raise InsecureBind(
            f"refusing to listen on {host!r} with no API key configured (every caller "
            "would be admin); pass api_key=..., a KeyRing, or allow_insecure=True")
    httpd = ThreadingHTTPServer((host, port), make_handler(service, ring, __version__,
                                                           max_body, timeout))
    httpd.daemon_threads = True
    httpd.verbose = verbose
    print(f"NoMem HTTP API on http://{host}:{port}  (Ctrl+C to stop)", file=sys.stderr, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        service.close()
