from __future__ import annotations

import argparse
from datetime import date

from ukab.app.services.phase4_xgboost_calibrated import (
    XGBoostCalibratedTrainOptions,
    train_xgboost_calibrated,
)


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train calibrated XGBoost model.")
    parser.add_argument("--start-date", type=_parse_date, default=date(2013, 1, 1))
    parser.add_argument("--end-date", type=_parse_date, default=None)
    parser.add_argument(
        "--calibration-method", choices=["isotonic", "sigmoid"], default="isotonic"
    )
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--calibration-frac", type=float, default=0.2)
    parser.add_argument("--output-dir", type=str, default="artifacts/models/xgboost_calibrated")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--max-depth", type=int, default=3)
    return parser.parse_args()


def _fmt(v: float | None) -> str:
    return "na" if v is None else f"{v:.6f}"


def main() -> int:
    args = _parse_args()
    result = train_xgboost_calibrated(
        XGBoostCalibratedTrainOptions(
            start_date=args.start_date,
            end_date=args.end_date,
            output_dir=args.output_dir,
            overwrite=bool(args.overwrite),
            calibration_method=args.calibration_method,
            train_frac=args.train_frac,
            calibration_frac=args.calibration_frac,
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
        )
    )
    raw_test = result["raw_test_metrics_examples"]
    cal_test = result["calibrated_test_metrics_examples"]
    raw_bout = result["raw_test_metrics_bout_level"]
    cal_bout = result["calibrated_test_metrics_bout_level"]

    print("XGBOOST_CALIBRATION_DONE")
    print(f"calibration_method={result['calibration_method']}")
    print(f"original_modeling_rows={result['original_modeling_rows']}")
    print(f"train_bouts={result['train_bouts']}")
    print(f"calibration_bouts={result['calibration_bouts']}")
    print(f"test_bouts={result['test_bouts']}")
    print(f"train_examples_after_mirroring={result['train_examples_after_mirroring']}")
    print(
        "calibration_examples_after_mirroring="
        f"{result['calibration_examples_after_mirroring']}"
    )
    print(f"test_examples_after_mirroring={result['test_examples_after_mirroring']}")
    print(f"neutral_orientation_enabled={result['neutral_orientation_enabled']}")
    print(f"pairwise_mirroring_enabled={result['pairwise_mirroring_enabled']}")
    print(f"train_date_min={result['train_date_min']}")
    print(f"train_date_max={result['train_date_max']}")
    print(f"calibration_date_min={result['calibration_date_min']}")
    print(f"calibration_date_max={result['calibration_date_max']}")
    print(f"test_date_min={result['test_date_min']}")
    print(f"test_date_max={result['test_date_max']}")
    print(f"features_used={result['features_used']}")
    print(f"raw_test_log_loss={_fmt(raw_test['log_loss'])}")
    print(f"calibrated_test_log_loss={_fmt(cal_test['log_loss'])}")
    print(f"raw_test_brier={_fmt(raw_test['brier_score'])}")
    print(f"calibrated_test_brier={_fmt(cal_test['brier_score'])}")
    print(f"raw_test_auc={_fmt(raw_test['roc_auc'])}")
    print(f"calibrated_test_auc={_fmt(cal_test['roc_auc'])}")
    print(f"raw_test_ece={_fmt(raw_test['ece'])}")
    print(f"calibrated_test_ece={_fmt(cal_test['ece'])}")
    print(f"raw_bout_level_test_log_loss={_fmt(raw_bout['log_loss'])}")
    print(f"calibrated_bout_level_test_log_loss={_fmt(cal_bout['log_loss'])}")
    print(f"raw_bout_level_test_brier={_fmt(raw_bout['brier_score'])}")
    print(f"calibrated_bout_level_test_brier={_fmt(cal_bout['brier_score'])}")
    print(f"raw_bout_level_test_auc={_fmt(raw_bout['roc_auc'])}")
    print(f"calibrated_bout_level_test_auc={_fmt(cal_bout['roc_auc'])}")
    print(f"raw_bout_level_test_ece={_fmt(raw_bout['ece'])}")
    print(f"calibrated_bout_level_test_ece={_fmt(cal_bout['ece'])}")
    print(f"metrics_path={result['metrics_path']}")
    print(f"base_model_path={result['base_model_path']}")
    print(f"calibrator_path={result['calibrator_path']}")
    print(f"predictions_examples_path={result['predictions_examples_path']}")
    print(f"predictions_bout_level_path={result['predictions_bout_level_path']}")
    print(f"report_path={result['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
