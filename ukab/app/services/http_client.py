from __future__ import annotations

import time
from threading import Lock
from typing import TypedDict

import httpx

USER_AGENT = "ukab-bot/0.1 (respectful; contact: local)"
MIN_REQUEST_DELAY_SECONDS = 1.0
MAX_ATTEMPTS = 4
BACKOFF_BASE_SECONDS = 0.5

_LAST_REQUEST_TIME = 0.0
_RATE_LIMIT_LOCK = Lock()


class FetchResult(TypedDict):
    url: str
    status_code: int
    content_type: str | None
    text: str


def _wait_for_rate_limit() -> None:
    global _LAST_REQUEST_TIME

    with _RATE_LIMIT_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_REQUEST_TIME
        if elapsed < MIN_REQUEST_DELAY_SECONDS:
            time.sleep(MIN_REQUEST_DELAY_SECONDS - elapsed)
        _LAST_REQUEST_TIME = time.monotonic()


def _backoff_seconds(attempt: int) -> float:
    return BACKOFF_BASE_SECONDS * (2.0**attempt)


def _should_retry_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code <= 599


def fetch_url(url: str) -> FetchResult:
    timeout = httpx.Timeout(connect=5.0, read=20.0, write=20.0, pool=5.0)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "*/*",
    }

    with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
        for attempt in range(MAX_ATTEMPTS):
            _wait_for_rate_limit()

            try:
                response = client.get(url)
            except httpx.RequestError as exc:
                if attempt == MAX_ATTEMPTS - 1:
                    raise RuntimeError(f"Request failed for {url}: {exc}") from exc

                time.sleep(_backoff_seconds(attempt))
                continue

            if _should_retry_status(response.status_code):
                if attempt == MAX_ATTEMPTS - 1:
                    raise RuntimeError(
                        f"Request returned retryable status {response.status_code} for {url}."
                    )

                time.sleep(_backoff_seconds(attempt))
                continue

            return {
                "url": url,
                "status_code": response.status_code,
                "content_type": response.headers.get("content-type"),
                "text": response.text,
            }

    raise RuntimeError(f"Failed to fetch URL after retries: {url}")
