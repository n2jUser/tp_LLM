"""
Synchronous webhook dispatcher with exponential back-off retry.

Synchronous (not async) because it runs inside a Celery worker task,
which executes in a regular thread pool — not an asyncio event loop.

Retry strategy:
  Attempt 1 → immediate
  Attempt 2 → 2s
  Attempt 3 → 4s
  Attempt 4 → 8s
  Attempt 5 → 16s
  Total worst-case wait ≈ 30s

A 4xx response (except 429) is NOT retried — the backend rejected the payload,
retrying would be pointless. 5xx and network errors ARE retried.
"""

import logging
import time
from typing import Optional

import httpx

from app.config import settings
from app.schemas import WebhookPayload

logger = logging.getLogger(__name__)


# Status codes that indicate a transient server-side issue → worth retrying
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

def dispatch_webhook(webhook_url: str, payload: WebhookPayload) -> bool:
    """
    POST `payload` as JSON to `webhook_url`.

    Returns True if the webhook was accepted (2xx or non-retryable 4xx).
    Returns False if all retry attempts were exhausted.
    """
    payload_dict = payload.model_dump(mode="json")

    for attempt in range(1, settings.webhook_max_retries + 1):
        try:
            with httpx.Client(timeout=settings.webhook_timeout_seconds) as client:
                response = client.post(
                    webhook_url,
                    json=payload_dict,
                    headers={"Content-Type": "application/json"},
                )

            if response.status_code not in _RETRYABLE_STATUS_CODES:
                if response.is_success:
                    logger.info(
                        "Webhook delivered — job_id=%s status=%d",
                        payload.job_id, response.status_code,
                    )
                else:
                    # Non-retryable client error (400, 401, 403, 404, 422 …)
                    logger.error(
                        "Webhook rejected by backend — job_id=%s status=%d body=%r — "
                        "not retrying (client error).",
                        payload.job_id, response.status_code, response.text[:200],
                    )
                return True  # Either success or a definitive failure — stop retrying

            logger.warning(
                "Webhook attempt %d/%d got retryable status %d — job_id=%s",
                attempt, settings.webhook_max_retries,
                response.status_code, payload.job_id,
            )

        except httpx.TimeoutException:
            logger.warning(
                "Webhook attempt %d/%d timed out after %ds — job_id=%s",
                attempt, settings.webhook_max_retries,
                settings.webhook_timeout_seconds, payload.job_id,
            )
        except httpx.RequestError as exc:
            logger.warning(
                "Webhook attempt %d/%d failed with network error: %s — job_id=%s",
                attempt, settings.webhook_max_retries, exc, payload.job_id,
            )

        if attempt < settings.webhook_max_retries:
            sleep_seconds = settings.webhook_retry_backoff_base ** attempt
            logger.info("Retrying webhook in %.1fs …", sleep_seconds)
            time.sleep(sleep_seconds)

    logger.error(
        "Webhook permanently failed after %d attempts — job_id=%s url=%s",
        settings.webhook_max_retries, payload.job_id, webhook_url,
    )
    return False

