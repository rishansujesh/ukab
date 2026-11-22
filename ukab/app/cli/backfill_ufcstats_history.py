from __future__ import annotations

import argparse
from datetime import date

from ukab.app.services.ufcstats_history_backfill import BackfillOptions, backfill_ufcstats_history


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill UFCStats historical data locally.")
    parser.add_argument("--since-date", type=_parse_date, default=date(2013, 1, 1))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-fetch-events", action="store_true")
    parser.add_argument("--skip-fetch-fights", action="store_true")
    parser.add_argument("--skip-fighter-details", action="store_true")
    parser.add_argument("--skip-rebuild-phase3", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    summary = backfill_ufcstats_history(
        BackfillOptions(
            since_date=args.since_date,
            limit=args.limit,
            dry_run=bool(args.dry_run),
            skip_fetch_events=bool(args.skip_fetch_events),
            skip_fetch_fights=bool(args.skip_fetch_fights),
            skip_fighter_details=bool(args.skip_fighter_details),
            skip_rebuild_phase3=bool(args.skip_rebuild_phase3),
        )
    )

    if summary["mode"] == "dry_run":
        print("BACKFILL_UFCSTATS_HISTORY_DRY_RUN")
        print(f"completed_event_urls_seen={summary['completed_event_urls_seen']}")
        print(f"event_urls_selected={summary['event_urls_selected']}")
        print(f"event_pages_already_stored={summary['event_pages_already_stored']}")
        print(f"event_pages_to_fetch={summary['event_pages_to_fetch']}")
        print(f"estimated_fight_pages_to_fetch={summary['estimated_fight_pages_to_fetch']}")
        print(f"would_rebuild_phase3={summary['would_rebuild_phase3']}")
        return 0

    print("BACKFILL_UFCSTATS_HISTORY_DONE")
    print(f"completed_event_urls_seen={summary['completed_event_urls_seen']}")
    print(f"event_urls_selected={summary['event_urls_selected']}")
    print(f"event_pages_fetched={summary['event_pages_fetched']}")
    print(f"event_pages_already_stored={summary['event_pages_already_stored']}")
    print(f"events_persisted={summary['events_persisted']}")
    print(f"bouts_created={summary['bouts_created']}")
    print(f"bouts_updated={summary['bouts_updated']}")
    print(f"fight_pages_fetched={summary['fight_pages_fetched']}")
    print(f"fight_pages_already_stored={summary['fight_pages_already_stored']}")
    print(f"fight_stats_persisted={summary['fight_stats_persisted']}")
    print(f"fight_results_persisted_or_seen={summary['fight_results_persisted_or_seen']}")
    print(f"fighter_pages_fetched={summary['fighter_pages_fetched']}")
    print(f"fighter_pages_already_stored={summary['fighter_pages_already_stored']}")
    print(f"fighter_details_parsed={summary['fighter_details_parsed']}")
    print(f"eligible_bouts={summary['eligible_bouts']}")
    print(f"fighter_snapshots={summary['fighter_snapshots']}")
    print(f"training_feature_rows={summary['training_feature_rows']}")
    print(f"failures={summary['failures']}")
    return 0 if int(summary["failures"]) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
