from __future__ import annotations

from ukab.app.services.phase3_training_features import export_training_features_csv


def main() -> int:
    path = export_training_features_csv()
    print("EXPORT_TRAINING_FEATURES_CSV_DONE")
    print(f"path={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
