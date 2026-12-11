"""API keys bound to a tenant and users (nomem.auth)."""

import json

import pytest

from nomem import MemoryService
from nomem.auth import ADMIN, ApiKey, Forbidden, KeyRing, key_entry, new_key


def _ring():
    ring = KeyRing()
    ring.add("a-secret", ApiKey("acme-alice", "acme", "alice"))
    ring.add("g-secret", ApiKey("globex", "globex"))
    return ring


def test_isolation_holds_in_the_store():
    svc = MemoryService(":memory:")
    ring = _ring()
    a, g = ring.lookup("a-secret"), ring.lookup("g-secret")
    svc.add("secret alpha", user_id=a.store_user(None, write=True))
    assert svc.search("secret alpha", user_id=g.store_user("alice")) == []
    assert a.store_user(None) == "acme::alice" and g.store_user("alice") == "globex::alice"
    with pytest.raises(Forbidden):
        a.store_user("bob")


def test_keys_file_round_trip(tmp_path):
    secret = new_key()
    assert secret.startswith("nm_") and len(secret) > 40
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [key_entry(secret, "app", tenant="acme", user="ann", read_only=True)]}))
    assert secret not in path.read_text()
    ring = KeyRing.build(keys_file=str(path))
    k = ring.lookup(secret)
    assert k.name == "app" and k.tenant == "acme" and not k.writable
    assert ring.lookup("nm_wrong") is None and ring.lookup(None) is None
    with pytest.raises(ValueError):
        key_entry(secret, "bad", tenant="a::b")
    path.write_text(json.dumps({"keys": [{"name": "x", "key": "k", "mode": "admin"}]}))
    with pytest.raises(ValueError):
        KeyRing.build(keys_file=str(path))


def test_admin_key_uses_raw_ids_and_prefixes_are_enforced():
    assert ADMIN.store_user("acme::alice") == "acme::alice"
    team = ApiKey("t", "acme", user_prefix="team/")
    assert team.store_user("team/x") == "acme::team/x"
    with pytest.raises(Forbidden):
        team.store_user("teamx")
    with pytest.raises(Forbidden):
        ApiKey("ro", writable=False).store_user("u", write=True)
