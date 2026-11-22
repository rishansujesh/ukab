from __future__ import annotations

import sys

from sqlalchemy import Select, distinct, select

from ukab.app.core.sa_db import get_engine
from ukab.app.models.raw_page import RawPage
from ukab.app.services.ufcstats_persist_event import persist_event_details


def _event_urls_query() -> Select[tuple[str]]:
    return (
        select(distinct(RawPage.url))
        .where(RawPage.source == "ufcstats")
        .where(RawPage.url.like("http://ufcstats.com/event-details/%"))
        .where(RawPage.http_status == 200)
        .order_by(RawPage.url.asc())
    )


def _list_stored_event_urls() -> list[str]:
    engine = get_engine()
    with engine.connect() as connection:
        urls = list(connection.execute(_event_urls_query()).scalars().all())
    return [url for url in urls if isinstance(url, str)]


def main() -> int:
    event_urls = _list_stored_event_urls()

    pages_seen = len(event_urls)
    events_persisted = 0
    total_fights = 0
    total_bouts_created = 0
    total_bouts_updated = 0
    failures = 0

    for event_url in event_urls:
        try:
            result = persist_event_details(event_url=event_url)
            events_persisted += 1
            total_fights += int(result.get("fights", 0))
            total_bouts_created += int(result.get("bouts_created", 0))
            total_bouts_updated += int(result.get("bouts_updated", 0))
        except Exception as exc:
            failures += 1
            print(f"PERSIST_EVENT_FAILURE url={event_url} error={exc}", file=sys.stderr)

    print("PERSIST_ALL_EVENTS_DONE")
    print(f"pages_seen={pages_seen}")
    print(f"events_persisted={events_persisted}")
    print(f"total_fights={total_fights}")
    print(f"total_bouts_created={total_bouts_created}")
    print(f"total_bouts_updated={total_bouts_updated}")
    print(f"failures={failures}")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
