from __future__ import annotations

from ukab.app.services.http_client import FetchResult, fetch_url
from ukab.app.services.raw_store import store_raw_page


def fetch_and_store(url: str) -> None:
    _ = fetch_and_store_with_result(url)


def fetch_and_store_with_result(url: str) -> FetchResult:
    result = fetch_url(url)
    store_raw_page(
        source="ufcstats",
        url=result["url"],
        status_code=result["status_code"],
        content_type=result["content_type"],
        body_text=result["text"],
    )
    return result
