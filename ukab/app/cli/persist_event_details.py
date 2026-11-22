from __future__ import annotations

import argparse
import sys
from typing import Any, cast

from ukab.app.services.ufcstats_persist_event import persist_event_details


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persist one UFCStats event-details page.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--event-url", help="UFCStats event-details URL")
    group.add_argument(
        "--raw-page-id",
        type=int,
        help="raw_pages.id for a stored UFCStats event page",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        result = persist_event_details(event_url=args.event_url, raw_page_id=args.raw_page_id)
    except Exception as exc:
        print(f"PERSIST_EVENT_ERROR {exc}", file=sys.stderr)
        return 1

    print("PERSIST_EVENT_OK")
    print(f"event_id={cast(Any, result.get('event_id'))}")
    print(f"event_ufcstats_id={cast(Any, result.get('event_ufcstats_id'))}")
    print(f"fights={cast(Any, result.get('fights'))}")
    print(f"bouts_created={cast(Any, result.get('bouts_created'))}")
    print(f"bouts_updated={cast(Any, result.get('bouts_updated'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
