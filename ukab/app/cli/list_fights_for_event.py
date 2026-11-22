from __future__ import annotations

import argparse
import sys

from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_parse_event import extract_fight_urls


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List fight detail URLs from the latest stored UFCStats event page."
    )
    parser.add_argument("--event-url", required=True, help="UFCStats event-details URL")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    try:
        content_text, _content_type = get_latest_raw_page(source="ufcstats", url=args.event_url)
        fight_urls = extract_fight_urls(content_text)
    except Exception as exc:
        print(f"LIST_FIGHTS_FOR_EVENT_ERROR {exc}", file=sys.stderr)
        return 1

    print(f"FIGHTS_COUNT {len(fight_urls)}")
    for url in fight_urls:
        print(url)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
