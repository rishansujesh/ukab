from __future__ import annotations

from ukab.app.services.phase3_snapshots import build_fighter_snapshots


def main() -> int:
    summary = build_fighter_snapshots()
    print("BUILD_FIGHTER_SNAPSHOTS_DONE")
    print(f"eligible_bouts_seen={summary['eligible_bouts_seen']}")
    print(f"snapshots_created={summary['snapshots_created']}")
    print(f"snapshots_updated={summary['snapshots_updated']}")
    print(f"snapshots_skipped={summary['snapshots_skipped']}")
    print(f"failed={summary['failed']}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
