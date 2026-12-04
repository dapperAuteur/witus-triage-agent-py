"""Mobile Text Alerts SMS sender.

Port of ``lib/sms.ts`` (Mobile Text Alerts API v3,
https://developers.mobile-text-alerts.com/api-reference/send). Only
``escalate_sms`` calls this, and only after the ``TRIAGE_EXECUTE`` gate has
passed. Nothing in the test suite reaches it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from dataclasses import dataclass
from typing import Literal

import httpx

from triage_agent.env import optional_env

logger = logging.getLogger("triage")

MTA_ENDPOINT = "https://api.mobile-text-alerts.com/v3/send"
E164_RE = re.compile(r"^\+\d{7,15}$")
REQUEST_TIMEOUT_SECONDS = 15.0
# MTA documents X-Request-Id as alphanumeric.
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9]{1,64}$")

# What happened to the text:
#   sent       MTA accepted it and returned a messageId. The only status that
#              counts as a new send (W5: no message id, no "sent").
#   duplicate  MTA answered 409 for this X-Request-Id, so an earlier request
#              with the same key already did the send. Nothing new went out.
#   dry_run    Outside production with no key or recipients. Logged, not sent,
#              and NOT reported as success.
#   failed     Refused, errored, or accepted without a message id.
SmsStatus = Literal["sent", "duplicate", "dry_run", "failed"]


@dataclass(frozen=True)
class SmsResult:
    # True only for `sent` with a `message_id`.
    ok: bool
    status: SmsStatus
    # MTA's `data.messageId`, present only when `status` is `sent`.
    message_id: str | None = None
    # The X-Request-Id used (absent for a dry run).
    request_id: str | None = None
    # An error code or short reason when not sent.
    detail: str | None = None


def parse_recipients(raw: str | None) -> list[str]:
    """A JSON array of E.164 numbers; anything else yields an empty list."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except ValueError:
        return []
    if not isinstance(parsed, list):
        return []
    return [v for v in parsed if isinstance(v, str) and E164_RE.match(v)]


def send_sms(
    text: str,
    recipients: list[str] | None = None,
    request_id: str | None = None,
) -> SmsResult:
    """Send ``text`` to the operator's phones.

    ``request_id`` is the idempotency token, sent as ``X-Request-Id``. MTA
    detects a re-sent request with the same id as a duplicate and answers
    ``409 Conflict`` instead of sending again. Pass a key derived from the run
    and action (``idempotency.action_idempotency_key``) so a retry of the same
    approval can never text twice. A random one is generated when absent.
    """
    api_key = optional_env("MOBILE_TEXT_ALERTS_API_KEY")
    to = (
        recipients
        if recipients is not None
        else parse_recipients(optional_env("MOBILE_TEXT_ALERTS_RECIPIENTS"))
    )

    if not api_key or not to:
        if os.environ.get("VERCEL_ENV") == "production":
            logger.error(
                "[sms] refusing to send: MOBILE_TEXT_ALERTS_API_KEY or recipients "
                "missing in production"
            )
            return SmsResult(ok=False, status="failed", detail="mta creds missing in production")
        # Unconfigured: log instead of sending so the agent still runs, but say
        # so. A dry run is not a send (W5).
        logger.warning(
            "[sms] MOBILE_TEXT_ALERTS_API_KEY or recipients missing. Dry run: nothing sent."
        )
        logger.warning("[sms:dry-run] %s", {"text": text, "recipientCount": len(to)})
        return SmsResult(ok=False, status="dry_run", detail="dry-run")

    req_id = request_id if request_id is not None else uuid.uuid4().hex
    if not REQUEST_ID_RE.match(req_id):
        # MTA documents the id as alphanumeric; refuse rather than guess how it
        # treats anything else.
        return SmsResult(ok=False, status="failed", detail="invalid-request-id")
    try:
        res = httpx.post(
            MTA_ENDPOINT,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "X-Request-Id": req_id,
            },
            json={"message": text, "subscribers": to},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except Exception as err:  # fetch() in the TypeScript code catches everything too
        return SmsResult(
            ok=False, status="failed", request_id=req_id, detail=f"mta-fetch-{type(err).__name__}"
        )

    # 409: MTA already accepted a request with this X-Request-Id; that earlier
    # request did the send. No duplicate, and no new message id.
    if res.status_code == 409:
        return SmsResult(
            ok=False, status="duplicate", request_id=req_id, detail="duplicate-suppressed"
        )
    try:
        body = res.json()
    except ValueError:
        body = {}
    if not res.is_success:
        err_type = body.get("type") if isinstance(body, dict) else None
        return SmsResult(
            ok=False,
            status="failed",
            request_id=req_id,
            detail=err_type or f"mta-{res.status_code}",
        )
    data = body.get("data") if isinstance(body, dict) else None
    message_id = data.get("messageId") if isinstance(data, dict) else None
    if not isinstance(message_id, str) or not message_id:
        # A 2xx without a message id is not proof of a send (W5).
        return SmsResult(ok=False, status="failed", request_id=req_id, detail="mta-no-message-id")
    return SmsResult(ok=True, status="sent", message_id=message_id, request_id=req_id)
