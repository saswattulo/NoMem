"""``nomem inspect``: a read-only, single-page UI over one memory store.

Lets a person browse what NoMem actually stored for a user: messages per
session, current facts (and superseded ones), flagged contradictions, and
ad-hoc search with scores. Stdlib only, no build step, no JavaScript
framework; the page is one inline file served at ``/``.

Every route is a GET that only reads the store. There is nothing here that
adds, edits or deletes a message, a fact or a session.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlparse

from .auth import InsecureBind, is_loopback
from .service import MemoryService


def _overview(svc: MemoryService, q: dict) -> dict:
    user = q.get("user_id") or "default"
    session = q.get("session_id") or "default"
    return {
        "user_id": user,
        "session_id": session,
        "users": svc.users(),
        "sessions": svc.sessions(user_id=user),
        "stats": svc.stats(user_id=user, session_id=session),
    }


def _messages(svc: MemoryService, q: dict) -> dict:
    user = q.get("user_id") or "default"
    session = q.get("session_id") or "default"
    limit = max(1, min(int(q.get("limit") or 50), 500))
    return {"messages": svc.messages(user_id=user, session_id=session, limit=limit)}


def _facts(svc: MemoryService, q: dict) -> dict:
    user = q.get("user_id") or "default"
    history = q.get("history") == "true"
    return svc.facts(user_id=user, history=history)


def _conflicts(svc: MemoryService, q: dict) -> dict:
    user = q.get("user_id") or "default"
    return {"conflicts": svc.conflicts(user_id=user)}


def _search(svc: MemoryService, q: dict) -> dict:
    query = q.get("q") or ""
    if not query:
        return {"hits": []}
    user = q.get("user_id") or "default"
    session = q.get("session_id") or "default"
    k = max(1, min(int(q.get("k") or 10), 100))
    scope = q.get("scope") or None
    return {"hits": svc.search(query, user_id=user, session_id=session, k=k, scope=scope)}


ROUTES: dict[str, Callable] = {
    "/api/overview": _overview,
    "/api/messages": _messages,
    "/api/facts": _facts,
    "/api/conflicts": _conflicts,
    "/api/search": _search,
}


def make_handler(service: MemoryService, version: str = ""):
    """A request handler class bound to ``service``; GET only, no auth."""

    class Handler(BaseHTTPRequestHandler):
        server_version = f"nomem-inspect/{version}"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet by default
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode(),
                      "application/json; charset=utf-8")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            path = url.path.rstrip("/") or "/"
            if path == "/":
                return self._send(200, _PAGE_BYTES, "text/html; charset=utf-8")
            fn = ROUTES.get(path)
            if fn is None:
                return self._json(404, {"error": f"no route for {path}", "code": "not_found"})
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                return self._json(200, fn(service, query))
            except ValueError as e:
                return self._json(400, {"error": str(e), "code": "invalid_input"})
            except Exception as e:  # pragma: no cover - last resort
                return self._json(500, {"error": str(e), "code": "internal"})

        def do_POST(self) -> None:
            self._json(405, {"error": "the inspector is read-only", "code": "not_found"})

        do_DELETE = do_PUT = do_POST

    return Handler


def serve(service: MemoryService, host: str = "127.0.0.1", port: int = 8421,
          allow_insecure: bool = False) -> None:
    """Serve the inspector UI over ``service`` until interrupted.

    There is no auth here at all (it's read-only, but still someone's whole
    memory store), so a non-loopback ``host`` is refused unless
    ``allow_insecure=True``.
    """
    from . import __version__

    if not is_loopback(host) and not allow_insecure:
        raise InsecureBind(
            f"refusing to listen on {host!r}: the memory inspector has no auth at all; "
            "pass allow_insecure=True to serve it beyond localhost deliberately")
    httpd = ThreadingHTTPServer((host, port), make_handler(service, __version__))
    httpd.daemon_threads = True
    print(f"NoMem inspector (read-only) on http://{host}:{port}  (Ctrl+C to stop)",
         file=sys.stderr, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        service.close()


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NoMem inspector</title>
<style>
  :root { color-scheme: dark light; }
  * { box-sizing: border-box; }
  body {
    font-family: ui-monospace, "SFMono-Regular", Consolas, Menlo, monospace;
    background: #0e1117; color: #d7dce2; margin: 0; padding: 1.5rem;
    font-size: 14px;
  }
  h1 { font-size: 1.1rem; margin: 0 0 1rem; color: #fff; }
  h1 small { color: #7d8793; font-weight: normal; }
  .row { display: flex; gap: .75rem; flex-wrap: wrap; align-items: center; margin-bottom: 1rem; }
  select, input, button {
    background: #161b22; color: #d7dce2; border: 1px solid #2a313c;
    border-radius: 6px; padding: .4rem .6rem; font: inherit;
  }
  button { cursor: pointer; }
  button:hover { border-color: #4a90e2; }
  label { color: #7d8793; font-size: .85em; }
  .stats { color: #7d8793; }
  .tabs { display: flex; gap: .25rem; border-bottom: 1px solid #2a313c; margin-bottom: 1rem; }
  .tab {
    padding: .5rem .9rem; cursor: pointer; color: #7d8793; border-bottom: 2px solid transparent;
  }
  .tab.active { color: #fff; border-color: #4a90e2; }
  .panel { display: none; }
  .panel.active { display: block; }
  .card {
    background: #161b22; border: 1px solid #2a313c; border-radius: 8px;
    padding: .75rem .9rem; margin-bottom: .6rem;
  }
  .card .meta { color: #7d8793; font-size: .8em; margin-bottom: .3rem; }
  .card .content { white-space: pre-wrap; word-break: break-word; }
  .tag {
    display: inline-block; background: #22283a; color: #9cb8ff; border-radius: 4px;
    padding: .05rem .4rem; font-size: .75em; margin-right: .3rem;
  }
  .tag.warn { background: #3a2222; color: #ff9c9c; }
  .tag.score { background: #1f3a2a; color: #9cffb8; }
  .empty { color: #7d8793; font-style: italic; }
  .older { opacity: .65; }
  .arrow { color: #7d8793; margin: 0 .4rem; }
</style>
</head>
<body>
<h1>NoMem inspector <small>read-only · local</small></h1>

<div class="row">
  <label>user <select id="user"></select></label>
  <label>session <select id="session"></select></label>
  <span class="stats" id="stats"></span>
</div>

<div class="tabs">
  <div class="tab active" data-tab="messages">Messages</div>
  <div class="tab" data-tab="facts">Facts</div>
  <div class="tab" data-tab="conflicts">Conflicts</div>
  <div class="tab" data-tab="search">Search</div>
</div>

<div class="panel active" id="panel-messages">
  <div id="messages"></div>
</div>

<div class="panel" id="panel-facts">
  <div class="row">
    <label><input type="checkbox" id="factHistory"> include superseded facts</label>
  </div>
  <div id="facts"></div>
</div>

<div class="panel" id="panel-conflicts">
  <div id="conflicts"></div>
</div>

<div class="panel" id="panel-search">
  <div class="row">
    <input id="query" placeholder="search this user's memory" style="flex: 1; min-width: 16rem;">
    <label><input type="checkbox" id="scopeUser"> every session</label>
    <button id="go">search</button>
  </div>
  <div id="search"></div>
</div>

<script>
const $ = (s) => document.querySelector(s);
const esc = (s) => (s ?? "").replace(/[&<>]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const fmt = (iso) => iso ? new Date(iso).toLocaleString() : "";

let state = { user: "default", session: "default" };

async function api(path, params) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(params || {})) if (v !== undefined && v !== "") url.searchParams.set(k, v);
  const res = await fetch(url);
  return res.json();
}

async function loadOverview() {
  let o = await api("/api/overview", { user_id: state.user, session_id: state.session });
  if (o.users.length && !o.users.includes(state.user)) {
    state.user = o.users[0];
    o = await api("/api/overview", { user_id: state.user, session_id: state.session });
  }
  const userSel = $("#user");
  if (userSel.childElementCount !== o.users.length || !state.userLoaded) {
    userSel.innerHTML = o.users.map((u) => `<option ${u === state.user ? "selected" : ""}>${esc(u)}</option>`).join("");
    state.userLoaded = true;
  }
  const sessions = o.sessions.length ? o.sessions : [state.session];
  if (!sessions.includes(state.session)) {
    state.session = sessions[0];
    o = await api("/api/overview", { user_id: state.user, session_id: state.session });
  }
  const sessSel = $("#session");
  sessSel.innerHTML = sessions.map((s) => `<option ${s === state.session ? "selected" : ""}>${esc(s)}</option>`).join("");
  $("#stats").textContent = `${o.stats.messages} message(s) in this session`;
}

function card(inner, cls) {
  return `<div class="card ${cls || ""}">${inner}</div>`;
}

async function loadMessages() {
  const { messages } = await api("/api/messages", { user_id: state.user, session_id: state.session, limit: 200 });
  $("#messages").innerHTML = messages.length
    ? messages.map((m) => card(
        `<div class="meta"><span class="tag">${esc(m.role)}</span>#${m.id} · ${fmt(m.created_at)}` +
        (m.flags && m.flags.length ? m.flags.map((f) => `<span class="tag warn">${esc(f)}</span>`).join("") : "") +
        `</div><div class="content">${esc(m.content)}</div>`
      )).join("")
    : `<p class="empty">no messages in this session</p>`;
}

async function loadFacts() {
  const history = $("#factHistory").checked;
  const data = await api("/api/facts", { user_id: state.user, history });
  const pinned = Object.entries(data.pinned || {}).map(([k, v]) =>
    card(`<div class="meta"><span class="tag">pinned</span>${esc(k)}</div><div class="content">${esc(v)}</div>`));
  const slots = (data.facts || []).map((f) =>
    card(`<div class="meta">${esc(f.subject)} <span class="arrow">&rarr;</span> ${esc(f.attribute)}` +
         (f.valid_to ? ` <span class="tag warn">superseded ${fmt(f.valid_to)}</span>` : "") +
         ` · since ${fmt(f.valid_from)}` +
         (f.source_message_id ? ` · from #${f.source_message_id}` : "") +
         `</div><div class="content">${esc(f.value)}</div>`, f.valid_to ? "older" : ""));
  const all = pinned.concat(slots);
  $("#facts").innerHTML = all.length ? all.join("") : `<p class="empty">no facts recorded yet</p>`;
}

async function loadConflicts() {
  const { conflicts } = await api("/api/conflicts", { user_id: state.user });
  $("#conflicts").innerHTML = conflicts.length
    ? conflicts.map((c) => card(
        `<div class="meta"><span class="tag warn">${esc(c.kind)}</span>${esc(c.detail || "")} ` +
        (c.confidence !== undefined && c.confidence !== null ? `<span class="tag">${c.confidence}</span>` : "") +
        `</div>` +
        `<div class="content older">#${c.older_id} · ${fmt(c.older_at)}<br>${esc(c.older)}</div>` +
        `<div class="arrow">&darr; superseded by</div>` +
        `<div class="content">#${c.newer_id} · ${fmt(c.newer_at)}<br>${esc(c.newer)}</div>`
      )).join("")
    : `<p class="empty">no contradictions flagged</p>`;
}

async function runSearch() {
  const q = $("#query").value.trim();
  if (!q) { $("#search").innerHTML = ""; return; }
  const scope = $("#scopeUser").checked ? "user" : "session";
  const { hits } = await api("/api/search", { user_id: state.user, session_id: state.session, q, scope, k: 20 });
  $("#search").innerHTML = hits.length
    ? hits.map((h) => card(
        `<div class="meta"><span class="tag score">score ${h.score}</span>` +
        `<span class="tag">${(h.reasons || []).join(", ")}</span> #${h.id} · ${fmt(h.created_at)}</div>` +
        `<div class="content">${esc(h.content)}</div>`
      )).join("")
    : `<p class="empty">no matches</p>`;
}

async function refresh() {
  await loadOverview();
  await Promise.all([loadMessages(), loadFacts(), loadConflicts()]);
}

for (const tab of document.querySelectorAll(".tab")) {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    $(`#panel-${tab.dataset.tab}`).classList.add("active");
  });
}

$("#user").addEventListener("change", (e) => { state.session = "default"; state.user = e.target.value; refresh(); });
$("#session").addEventListener("change", (e) => { state.session = e.target.value; refresh(); });
$("#factHistory").addEventListener("change", loadFacts);
$("#go").addEventListener("click", runSearch);
$("#query").addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(); });

refresh();
</script>
</body>
</html>
"""

_PAGE_BYTES = PAGE.encode("utf-8")
