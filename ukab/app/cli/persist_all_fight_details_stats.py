from __future__ import annotations

from ukab.app.services.ufcstats_bulk_ops import persist_all_fight_details_stats


def main() -> int:
    summary = persist_all_fight_details_stats()

    print("PERSIST_ALL_FIGHT_STATS_DONE")
    print(f"bouts_seen={summary['bouts_seen']}")
    print(f"persisted={summary['persisted']}")
    print(f"missing_raw_page={summary['missing_raw_page']}")
    print(f"no_stats_or_incomplete={summary['no_stats_or_incomplete']}")
    print(f"failed={summary['failed']}")
    print(f"total_totals_rows={summary['total_totals_rows']}")
    print(f"total_round_rows={summary['total_round_rows']}")
    print(f"total_target_rows={summary['total_target_rows']}")
    print(f"total_position_rows={summary['total_position_rows']}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
