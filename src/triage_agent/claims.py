"""One decision per run, and a record of who made it.

Port of two 2026-12-04 changes to ``resumeRun`` in the TypeScript
``lib/triage-runner.ts``:

* **The atomic claim (guardrail gap W4).** Checking that a thread is still
  waiting at ``human_approval`` is a read, and two decisions (a retry, two
  terminals) can both pass it. A claim lets exactly one of them go on. The
  TypeScript app does it with a conditional ``UPDATE triage_runs ... WHERE
  status = 'pending_approval'``. This port has no ``triage_runs`` table, so
  it inserts one row per thread into ``triage_decision_claims`` with
  ``ON CONFLICT DO NOTHING``. The first insert wins; every later one is
  refused. The row stays after a crash, so a thread that dies mid-execute
  cannot be decided again and text twice.
* **The approver in the record (task 21).** The claim row stores who decided
  (``decided_by``). The TypeScript routes pass the signed-in operator's
  email. The CLI takes ``--decided-by``; with none, the record says
  ``UNKNOWN_DECIDER``, never blank.

The table lives in the checkpointer's database (this repo's own, never the
TypeScript agent's) and is created on first use, like the checkpoint tables.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Protocol

from psycopg_pool import ConnectionPool

# Same text as UNKNOWN_DECIDER in the TypeScript lib/triage-runner.ts.
UNKNOWN_DECIDER = "unknown: no session identity at decision time"

CLAIMS_TABLE = "triage_decision_claims"

CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {CLAIMS_TABLE} (
    thread_id text PRIMARY KEY,
    decision text NOT NULL,
    decided_by text NOT NULL,
    action text NOT NULL,
    idempotency_key text,
    claimed_at text NOT NULL
)
"""

CLAIM_SQL = f"""
INSERT INTO {CLAIMS_TABLE}
    (thread_id, decision, decided_by, action, idempotency_key, claimed_at)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (thread_id) DO NOTHING
RETURNING thread_id
"""

GET_SQL = f"""
SELECT thread_id, decision, decided_by, action, idempotency_key, claimed_at
FROM {CLAIMS_TABLE}
WHERE thread_id = %s
"""


def resolve_decider(decided_by: str | None) -> str:
    """The name to record. A missing or blank identity is recorded as unknown."""
    return decided_by if decided_by and decided_by.strip() else UNKNOWN_DECIDER


@dataclass(frozen=True)
class Claim:
    thread_id: str
    decision: str
    decided_by: str
    # The proposed action type at decision time.
    action: str
    # Per run and action (idempotency.py). None for a rejection.
    idempotency_key: str | None
    claimed_at: str

    def to_wire(self) -> dict[str, Any]:
        """JSON-ready, with the TypeScript audit payload's camelCase names."""
        return {
            "threadId": self.thread_id,
            "decision": self.decision,
            "decidedBy": self.decided_by,
            "action": self.action,
            "idempotencyKey": self.idempotency_key,
            "claimedAt": self.claimed_at,
        }


class ClaimStore(Protocol):
    def claim(self, claim: Claim) -> bool:
        """Record ``claim`` if its thread has none yet. True only for the first."""
        ...

    def get(self, thread_id: str) -> Claim | None: ...


class MemoryClaimStore:
    """In-process store, for tests and the in-memory checkpointer."""

    def __init__(self) -> None:
        self._claims: dict[str, Claim] = {}
        self._lock = threading.Lock()

    def claim(self, claim: Claim) -> bool:
        with self._lock:
            if claim.thread_id in self._claims:
                return False
            self._claims[claim.thread_id] = claim
            return True

    def get(self, thread_id: str) -> Claim | None:
        return self._claims.get(thread_id)


class PostgresClaimStore:
    """Claims in the checkpointer's database, through its pool.

    The pool runs with ``autocommit=True`` and ``row_factory=dict_row``
    (checkpointer.py), so each statement commits on its own and the insert is
    the atomic step.
    """

    def __init__(self, pool: ConnectionPool[Any]) -> None:
        self._pool = pool
        self._setup_done = False

    def setup(self) -> None:
        if not self._setup_done:
            with self._pool.connection() as conn:
                conn.execute(CREATE_TABLE_SQL)
            self._setup_done = True

    def claim(self, claim: Claim) -> bool:
        self.setup()
        params = (
            claim.thread_id,
            claim.decision,
            claim.decided_by,
            claim.action,
            claim.idempotency_key,
            claim.claimed_at,
        )
        with self._pool.connection() as conn:
            row = conn.execute(CLAIM_SQL, params).fetchone()
        return row is not None

    def get(self, thread_id: str) -> Claim | None:
        self.setup()
        with self._pool.connection() as conn:
            row = conn.execute(GET_SQL, (thread_id,)).fetchone()
        if row is None:
            return None
        return Claim(
            thread_id=row["thread_id"],
            decision=row["decision"],
            decided_by=row["decided_by"],
            action=row["action"],
            idempotency_key=row["idempotency_key"],
            claimed_at=row["claimed_at"],
        )
