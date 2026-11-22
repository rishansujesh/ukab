from __future__ import annotations

from ukab.app.services.ufcstats_persist_fight_results import persist_all_fight_results


def main() -> int:
    summary = persist_all_fight_results()
    print("PERSIST_ALL_FIGHT_RESULTS_DONE")
    print(f"bouts_seen={summary['bouts_seen']}")
    print(f"updated={summary['updated']}")
    print(f"no_result_or_incomplete={summary['no_result_or_incomplete']}")
    print(f"missing_raw_page={summary['missing_raw_page']}")
    print(f"failed={summary['failed']}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
