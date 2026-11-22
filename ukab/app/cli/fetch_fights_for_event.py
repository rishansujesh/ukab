from __future__ import annotations

import argparse
import sys
from typing import cast

from sqlalchemy import text

from ukab.app.core.sa_db import get_engine
from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_parse_event import extract_fight_urls
from ukab.app.services.ufcstats_raw_fetch import fetch_and_store


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch/store raw UFCStats fight detail pages.")
    parser.add_argument("--event-url", required=True, help="UFCStats event-details URL")
    parser.add_argument("--limit", type=int, default=5, help="Number of fight pages to fetch")
    return parser.parse_args()


def _get_latest_status(source: str, url: str) -> int:
    query = text(
        """
        SELECT http_status
        FROM raw_pages
        WHERE source = :source AND url = :url
        ORDER BY fetched_at DESC
        LIMIT 1
        """
    )

    engine = get_engine()
    with engine.connect() as connection:
        row = connection.execute(query, {"source": source, "url": url}).mappings().first()

    if row is None or row["http_status"] is None:
        raise RuntimeError(f"No stored status found for source='{source}' and url='{url}'.")

    return cast(int, row["http_status"])


def main() -> int:
    args = _parse_args()
    limit = max(args.limit, 0)

    try:
        content_text, _content_type = get_latest_raw_page(source="ufcstats", url=args.event_url)
        fight_urls = extract_fight_urls(content_text)
    except Exception as exc:
        print(f"FETCH_FIGHTS_ERROR {exc}", file=sys.stderr)
        return 1

    selected_urls = fight_urls[:limit]
    total = len(selected_urls)
    print(f"FETCH_FIGHTS_START {total}")

    n_ok = 0
    for url in selected_urls:
        try:
            fetch_and_store(url)
            status = _get_latest_status(source="ufcstats", url=url)
            print(f"FETCHED {status} {url}")
            n_ok += 1
        except Exception as exc:
            print(f"FETCH_ERROR {url} {exc}", file=sys.stderr)

    print(f"FETCH_FIGHTS_OK {n_ok}/{total}")
    return 0 if n_ok == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
