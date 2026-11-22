from __future__ import annotations

from ukab.app.services.phase3_training_features import build_training_features


def main() -> int:
    summary = build_training_features()
    print("BUILD_TRAINING_FEATURES_DONE")
    print(f"eligible_bouts_seen={summary['eligible_bouts_seen']}")
    print(f"feature_rows_created={summary['feature_rows_created']}")
    print(f"feature_rows_updated={summary['feature_rows_updated']}")
    print(f"skipped={summary['skipped']}")
    print(f"failed={summary['failed']}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
