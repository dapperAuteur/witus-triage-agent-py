"""Idempotency keys for side-effecting actions.

Port of ``agent/idempotency.ts`` (guardrail gap W4). One key per (run,
action): the same approval retried, resumed after a crash, or run twice
always produces the same key, and a different run never does. The key is 32
lowercase hex characters, which fits the SMS provider's "alphanumeric"
``X-Request-Id`` rule (sms.py). The run id is the LangGraph thread id.
"""

from __future__ import annotations

import hashlib


def action_idempotency_key(run_id: str, action: str) -> str:
    return hashlib.sha256(f"{run_id}:{action}".encode()).hexdigest()[:32]
