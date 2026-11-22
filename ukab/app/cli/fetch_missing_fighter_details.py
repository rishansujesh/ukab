from __future__ import annotations

from ukab.app.services.ufcstats_bulk_ops import fetch_missing_fighter_details


def main() -> int:
    summary = fetch_missing_fighter_details()

    print("FETCH_MISSING_FIGHTER_DETAILS_DONE")
    print(f"fighters_seen={summary['fighters_seen']}")
    print(f"fighter_urls_discovered={summary['fighter_urls_discovered']}")
    print(f"already_stored={summary['already_stored']}")
    print(f"fetched={summary['fetched']}")
    print(f"missing_url={summary['missing_url']}")
    print(f"failed={summary['failed']}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
