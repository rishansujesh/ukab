from __future__ import annotations

import sys

from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_parse_events import COMPLETED_EVENTS_URL, extract_event_urls


def main() -> int:
    try:
        content_text, _content_type = get_latest_raw_page(
            source="ufcstats", url=COMPLETED_EVENTS_URL
        )
        event_urls = extract_event_urls(content_text)
    except Exception as exc:
        print(f"LIST_EVENTS_ERROR {exc}", file=sys.stderr)
        return 1

    print(f"EVENTS_COUNT {len(event_urls)}")
    for url in event_urls[:10]:
        print(url)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
