from __future__ import annotations

from typing import Any, cast

from ukab.app.services.training_dataset_summary import summarize_training_dataset


def main() -> int:
    summary = summarize_training_dataset()
    print("TRAINING_DATASET_SUMMARY")
    keys = [
        "total_fighters",
        "total_events",
        "total_bouts",
        "completed_results",
        "completed_with_winner",
        "completed_no_winner_draw_or_nc",
        "incomplete_or_upcoming",
        "women_bouts",
        "eligible_bouts",
        "fighter_snapshots",
        "training_feature_rows",
        "event_date_min",
        "event_date_max",
        "eligible_event_date_min",
        "eligible_event_date_max",
        "training_rows_with_a_prior_bout",
        "training_rows_with_b_prior_bout",
        "training_rows_with_both_prior_bouts",
        "training_rows_with_either_debut",
        "training_rows_with_nonzero_striking_diff",
        "training_rows_with_nonzero_grappling_diff",
        "duplicate_bouts_by_ufcstats_id",
        "duplicate_snapshots",
        "duplicate_training_feature_rows",
    ]
    for key in keys:
        print(f"{key}={summary[key]}")

    print("BY_YEAR")
    by_year = cast(list[dict[str, Any]], summary["by_year"])
    for row in by_year:
        print(
            "year={year} eligible_bouts={eligible} avg_a_prior={avg_a} avg_b_prior={avg_b} "
            "pct_both_prior={pct_both} pct_nonzero_striking_diff={pct_strike}".format(
                year=row.get("event_year"),
                eligible=row.get("eligible_bouts"),
                avg_a=row.get("avg_a_prior"),
                avg_b=row.get("avg_b_prior"),
                pct_both=row.get("pct_both_prior"),
                pct_strike=row.get("pct_nonzero_striking_diff"),
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
