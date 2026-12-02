"""Small helpers that reproduce JavaScript formatting the TypeScript agent relies on.

The TypeScript agent writes timestamps with ``new Date().toISOString()`` and
prints numbers with template literals. Python formats both differently by
default (``+00:00`` instead of ``Z``, ``1.0`` instead of ``1``). These helpers
keep the strings this port produces identical to the TypeScript ones.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any


def to_js_iso(value: datetime) -> str:
    """Format like JavaScript ``Date.toISOString()``: UTC, milliseconds, ``Z``."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    utc = value.astimezone(UTC)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc.microsecond // 1000:03d}Z"


def now_iso() -> str:
    """``new Date().toISOString()``."""
    return to_js_iso(datetime.now(UTC))


def js_number(value: float) -> str:
    """Format a number the way a JavaScript template literal does (``1`` not ``1.0``)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if value.is_integer():
        return str(int(value))
    return repr(value)


def js_string(value: Any) -> str:
    """Approximate JavaScript ``String(value)`` for JSON-like values."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return js_number(value)
    if value is None:
        return "null"
    if isinstance(value, list):
        return ",".join("" if v is None else js_string(v) for v in value)
    if isinstance(value, dict):
        return "[object Object]"
    return str(value)


def js_json_stringify(value: Any) -> str:
    """``JSON.stringify(value)`` for JSON-like data: compact, non-ASCII kept."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
