import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from nomem import MemoryService
from nomem.inspector import make_handler


@pytest.fixture
def api():
    svc = MemoryService(":memory:")
    svc.add("My favorite color is blue.", user_id="default", session_id="s1")
    svc.add("Actually my favorite color is green now.", user_id="default", session_id="s1")
    svc.add("I live in Oslo.", user_id="other", session_id="s2")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc, version="t"))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(method, path):
        req = urllib.request.Request(base + path, method=method)
        try:
            with urllib.request.urlopen(req) as r:
                body = r.read()
                return r.status, json.loads(body) if r.headers.get("Content-Type", "").startswith("application/json") else body
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    yield call
    httpd.shutdown()
    svc.close()


def test_root_serves_the_html_page(api):
    status, body = api("GET", "/")
    assert status == 200
    assert b"<title>NoMem inspector</title>" in body


def test_overview_lists_users_and_sessions(api):
    status, body = api("GET", "/api/overview?user_id=default&session_id=s1")
    assert status == 200
    assert body["users"] == ["default", "other"]
    assert body["sessions"] == ["s1"]
    assert body["stats"]["messages"] == 2


def test_overview_lists_a_non_default_users_own_sessions(api):
    status, body = api("GET", "/api/overview?user_id=other&session_id=default")
    assert status == 200
    assert body["sessions"] == ["s2"]
    assert body["stats"]["messages"] == 0


def test_messages_are_newest_first(api):
    status, body = api("GET", "/api/messages?user_id=default&session_id=s1")
    assert status == 200
    contents = [m["content"] for m in body["messages"]]
    assert contents == ["Actually my favorite color is green now.", "My favorite color is blue."]


def test_facts_shows_the_current_slot_only_by_default(api):
    status, body = api("GET", "/api/facts?user_id=default")
    assert status == 200
    assert [f["value"] for f in body["facts"]] == ["green"]


def test_facts_history_includes_the_superseded_value(api):
    status, body = api("GET", "/api/facts?user_id=default&history=true")
    assert status == 200
    assert sorted(f["value"] for f in body["facts"]) == ["blue", "green"]


def test_conflicts_flags_the_contradiction(api):
    status, body = api("GET", "/api/conflicts?user_id=default")
    assert status == 200
    [c] = body["conflicts"]
    assert c["older"] == "My favorite color is blue."
    assert c["newer"] == "Actually my favorite color is green now."


def test_search_finds_the_matching_message(api):
    status, body = api("GET", "/api/search?user_id=default&session_id=s1&q=color")
    assert status == 200
    assert body["hits"]
    assert all("color" in h["content"].lower() for h in body["hits"])


def test_search_without_a_query_is_empty(api):
    status, body = api("GET", "/api/search?user_id=default&session_id=s1")
    assert status == 200
    assert body["hits"] == []


def test_users_cannot_see_each_others_messages(api):
    status, body = api("GET", "/api/messages?user_id=other&session_id=s2")
    assert [m["content"] for m in body["messages"]] == ["I live in Oslo."]
    status, body = api("GET", "/api/messages?user_id=default&session_id=s2")
    assert body["messages"] == []


def test_unknown_route_is_404(api):
    status, body = api("GET", "/api/nope")
    assert status == 404
    assert body["code"] == "not_found"


def test_the_inspector_is_read_only(api):
    status, body = api("POST", "/api/messages")
    assert status == 405
