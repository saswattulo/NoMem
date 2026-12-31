"""API keys for the NoMem servers, each bound to a tenant and a set of users.

With one shared key, any caller could name any ``user_id`` and read or erase
that user's memory. A key file fixes that: every key carries

``tenant``
    A namespace (letters, digits, ``_ . -``). The key's users are stored as
    ``"<tenant>::<user_id>"``, so two tenants can both have a user ``alice``
    and never see each other, and every store query (search included) is
    filtered by that id before anything is ranked.
``user`` / ``user_prefix``
    The users the key may act for: exactly ``user`` (also the default when a
    request names no user), or any id that starts with ``user_prefix``
    (``""`` = every user of the tenant).
``mode``
    ``"read-write"`` (default) or ``"read-only"``: a read-only key can build
    contexts and search but not store, pin, forget or erase.

The file is JSON::

    {"keys": [
      {"name": "acme-web", "sha256": "<hex of the key>", "tenant": "acme",
       "user_prefix": "", "mode": "read-write"},
      {"name": "alice-phone", "sha256": "...", "tenant": "acme", "user": "alice",
       "mode": "read-only"}
    ]}

Store the SHA-256 of each key, not the key (``nomem keygen`` prints both);
``"key": "<plain key>"`` also works for tests. A single ``--api-key`` /
``NOMEM_API_KEY`` still works as before: an admin key with no tenant that
may act for any user.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from dataclasses import dataclass
from typing import Optional

TENANT_SEP = "::"
_TENANT = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
_MODES = {"read-write": True, "rw": True, "read-only": False, "ro": False}

#: Hosts a server binds to that only this machine can reach.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def is_loopback(host: str) -> bool:
    """Whether ``host`` only accepts connections from this machine."""
    return host in LOOPBACK_HOSTS


class InsecureBind(ValueError):
    """Refused to listen beyond localhost with no key and no explicit opt-in."""


class Forbidden(PermissionError):
    """The key may not do this (HTTP 403)."""


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True)
class ApiKey:
    """What one key may do. ``tenant=None`` means raw user ids (admin keys)."""

    name: str
    tenant: Optional[str] = None
    user: Optional[str] = None
    user_prefix: str = ""
    writable: bool = True

    def store_user(self, requested: Optional[str], *, write: bool = False) -> str:
        """The stored user id for ``requested`` (``None`` = the key's default).

        Raises :class:`Forbidden` if the key may not act for that user, or may
        not write.
        """
        if write and not self.writable:
            raise Forbidden(f"key {self.name!r} is read-only")
        user = requested or self.user or "default"
        if self.user is not None and user != self.user:
            raise Forbidden(f"key {self.name!r} may not act for user {user!r}")
        if not user.startswith(self.user_prefix):
            raise Forbidden(f"key {self.name!r} may not act for user {user!r}")
        return f"{self.tenant}{TENANT_SEP}{user}" if self.tenant else user


ADMIN = ApiKey("admin")  # no keys configured, or the legacy single key


class KeyRing:
    """Looks up the :class:`ApiKey` for a bearer token in constant time per key."""

    def __init__(self, keys: Optional[dict[str, ApiKey]] = None):
        self._by_digest = dict(keys or {})

    def __bool__(self) -> bool:
        return bool(self._by_digest)

    def __len__(self) -> int:
        return len(self._by_digest)

    def add(self, secret_or_digest: str, key: ApiKey, *, hashed: bool = False) -> None:
        self._by_digest[secret_or_digest.lower() if hashed else _digest(secret_or_digest)] = key

    def lookup(self, token: Optional[str]) -> Optional[ApiKey]:
        """The key for ``token``, or ``None``. Compares every stored digest."""
        if not token:
            return None
        got, found = _digest(token), None
        for digest, key in self._by_digest.items():
            if hmac.compare_digest(digest, got):
                found = key
        return found

    @classmethod
    def build(cls, api_key: Optional[str] = None, keys_file: Optional[str] = None) -> "KeyRing":
        """Keys from ``keys_file`` (JSON, see module docs) plus ``api_key`` as an admin key."""
        ring = cls()
        if api_key:
            ring.add(api_key, ADMIN)
        if keys_file:
            with open(keys_file, encoding="utf-8") as f:
                for entry in json.load(f).get("keys", []):
                    _add_entry(ring, entry)
        return ring


def _add_entry(ring: KeyRing, entry: dict) -> None:
    name = str(entry.get("name") or "key")
    tenant = entry.get("tenant")
    if tenant is not None and not _TENANT.fullmatch(str(tenant)):
        raise ValueError(f"key {name!r}: tenant must be 1-64 of A-Z a-z 0-9 _ . -")
    mode = str(entry.get("mode", "read-write")).lower()
    if mode not in _MODES:
        raise ValueError(f"key {name!r}: mode must be read-write or read-only")
    key = ApiKey(name, tenant, entry.get("user"), str(entry.get("user_prefix") or ""), _MODES[mode])
    if entry.get("sha256"):
        ring.add(str(entry["sha256"]), key, hashed=True)
    elif entry.get("key"):
        ring.add(str(entry["key"]), key)
    else:
        raise ValueError(f"key {name!r}: give sha256 (or key)")


def new_key() -> str:
    """A fresh random key: ``nm_`` and 43 URL-safe characters."""
    return "nm_" + secrets.token_urlsafe(32)


def key_entry(secret: str, name: str, tenant: Optional[str] = None, user: Optional[str] = None,
              user_prefix: str = "", read_only: bool = False) -> dict:
    """The key-file entry for ``secret`` (stores only its SHA-256)."""
    entry = {"name": name, "sha256": _digest(secret)}
    if tenant:
        entry["tenant"] = tenant
    if user:
        entry["user"] = user
    if user_prefix:
        entry["user_prefix"] = user_prefix
    entry["mode"] = "read-only" if read_only else "read-write"
    _add_entry(KeyRing(), entry)  # validate
    return entry
