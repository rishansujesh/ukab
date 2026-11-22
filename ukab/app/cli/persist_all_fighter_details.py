from __future__ import annotations

from ukab.app.services.ufcstats_persist_fighter_details import persist_all_fighter_details


def main() -> int:
    summary = persist_all_fighter_details()
    print("PERSIST_ALL_FIGHTER_DETAILS_DONE")
    print(f"fighters_seen={summary['fighters_seen']}")
    print(f"parsed={summary['parsed']}")
    print(f"updated={summary['updated']}")
    print(f"missing_raw_page={summary['missing_raw_page']}")
    print(f"failed={summary['failed']}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
