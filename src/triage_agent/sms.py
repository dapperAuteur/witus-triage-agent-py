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

import httpx

from triage_agent.env import optional_env

logger = logging.getLogger("triage")

MTA_ENDPOINT = "https://api.mobile-text-alerts.com/v3/send"
E164_RE = re.compile(r"^\+\d{7,15}$")
REQUEST_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class SmsResult:
    ok: bool
    # MTA's `data.messageId` on success; an error code or short reason on failure.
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
            return SmsResult(ok=False, detail="mta creds missing in production")
        # Unconfigured: log instead of sending so the agent still runs.
        logger.warning("[sms] MOBILE_TEXT_ALERTS_API_KEY or recipients missing. Dev-log fallback.")
        logger.warning("[sms:dev] %s", {"text": text, "recipientCount": len(to)})
        return SmsResult(ok=True, detail="dev-log")

    req_id = request_id or uuid.uuid4().hex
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
        return SmsResult(ok=False, detail=f"mta-fetch-{type(err).__name__}")

    # 409: MTA already accepted a request with this X-Request-Id. No duplicate.
    if res.status_code == 409:
        return SmsResult(ok=True, detail="duplicate-suppressed")
    try:
        body = res.json()
    except ValueError:
        body = {}
    if not res.is_success:
        err_type = body.get("type") if isinstance(body, dict) else None
        return SmsResult(ok=False, detail=err_type or f"mta-{res.status_code}")
    data = body.get("data") if isinstance(body, dict) else None
    message_id = data.get("messageId") if isinstance(data, dict) else None
    return SmsResult(ok=True, detail=message_id)
