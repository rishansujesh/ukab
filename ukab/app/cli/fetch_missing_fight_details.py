from __future__ import annotations

from ukab.app.services.ufcstats_bulk_ops import fetch_missing_fight_details


def main() -> int:
    summary = fetch_missing_fight_details()

    print("FETCH_MISSING_FIGHT_DETAILS_DONE")
    print(f"bouts_seen={summary['bouts_seen']}")
    print(f"already_stored={summary['already_stored']}")
    print(f"fetched={summary['fetched']}")
    print(f"failed={summary['failed']}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
