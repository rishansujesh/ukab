from __future__ import annotations

from ukab.app.services.modeling_eligibility import summarize_modeling_eligible_bouts


def main() -> int:
    summary = summarize_modeling_eligible_bouts()
    print("MODELING_ELIGIBLE_BOUTS_SUMMARY")
    print(f"total_bouts={summary['total_bouts']}")
    print(f"completed_results={summary['completed_results']}")
    print(f"completed_with_winner={summary['completed_with_winner']}")
    print(f"excluded_womens={summary['excluded_womens']}")
    print(f"excluded_draw_or_no_winner={summary['excluded_draw_or_no_winner']}")
    print(f"excluded_incomplete={summary['excluded_incomplete']}")
    print(f"eligible_bouts={summary['eligible_bouts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
