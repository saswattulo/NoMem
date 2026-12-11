"""Input checks shared by the HTTP API and the MCP server.

Each check returns the cleaned value or raises :class:`InvalidInput`, which
names the field, so servers answer every bad request the same way
(``{"error": ..., "code": "invalid_input", "field": ...}``) instead of
leaking a Python message such as an int() or overflow error.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from .guard import CLIENT_ROLES

MAX_CONTEXT_TOKENS = 200_000
MAX_K = 100
MAX_ID_CHARS = 256
MAX_QUERY_CHARS = 10_000
MAX_CONTENT_CHARS = 100_000
MAX_BATCH = 1_000
MAX_TIMESTAMP = 253_402_300_799  # 9999-12-31T23:59:59Z


class InvalidInput(ValueError):
    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field


def integer(value: Any, field: str, lo: int, hi: int, default: Optional[int] = None) -> Optional[int]:
    """An int in ``[lo, hi]``; ``None`` gives ``default``. Digit strings are accepted."""
    if value is None:
        return default
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidInput(field, "must be an integer")
    if not lo <= value <= hi:
        raise InvalidInput(field, f"must be between {lo} and {hi}")
    return value


def timestamp(value: Any, field: str = "timestamp") -> Optional[float]:
    """Unix seconds between 1970 and 9999, or ``None``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InvalidInput(field, "must be a number of seconds since 1970")
    if not 0 <= value <= MAX_TIMESTAMP:
        raise InvalidInput(field, "must be between 0 and 253402300799 (year 9999)")
    return float(value)


def text(value: Any, field: str, max_chars: int, *, required: bool = False,
         default: Optional[str] = None) -> Optional[str]:
    """A string of at most ``max_chars``; ``None`` gives ``default``."""
    if value is None or value == "":
        if required:
            raise InvalidInput(field, "is required")
        return default
    if not isinstance(value, str):
        raise InvalidInput(field, "must be a string")
    if len(value) > max_chars:
        raise InvalidInput(field, f"must be at most {max_chars} characters")
    return value


def ident(value: Any, field: str) -> Optional[str]:
    """A user or session id: a short string with no control characters, or ``None``."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    value = text(value, field, MAX_ID_CHARS)
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise InvalidInput(field, "must not contain control characters")
    return value


def role(value: Any) -> str:
    """A role a client may store: user (default), assistant or tool. Never system."""
    if value is None:
        return "user"
    if value not in CLIENT_ROLES:
        raise InvalidInput("role", f"must be one of {', '.join(CLIENT_ROLES)}"
                           + ("; system messages come from the server's --core" if value == "system" else ""))
    return value


def choice(value: Any, field: str, options: tuple) -> Optional[str]:
    if value is None or value == "":
        return None
    if value not in options:
        raise InvalidInput(field, f"must be one of {', '.join(options)}")
    return value


def flag(value: Any, field: str) -> bool:
    """A boolean; also accepts 1/0 and "true"/"false"/"yes"/"no" (query strings)."""
    if value is None or value == "":
        return False
    if isinstance(value, bool):
        return value
    s = str(value).lower()
    if s in ("1", "true", "yes"):
        return True
    if s in ("0", "false", "no"):
        return False
    raise InvalidInput(field, "must be true or false")


def message(m: Any, field: str = "message") -> dict:
    """One message object from a client, checked."""
    if not isinstance(m, dict):
        raise InvalidInput(field, "must be an object with role and content")
    caption = m.get("caption")
    if caption is not None and not (isinstance(caption, str) or (
            isinstance(caption, list) and all(isinstance(c, str) for c in caption))):
        raise InvalidInput("caption", "must be a string or a list of strings")
    meta = m.get("metadata")
    if meta is not None and not isinstance(meta, dict):
        raise InvalidInput("metadata", "must be an object")
    return {"content": text(m.get("content"), "content", MAX_CONTENT_CHARS, default=""),
            "role": role(m.get("role")), "timestamp": timestamp(m.get("timestamp")),
            "metadata": meta, "caption": caption}
