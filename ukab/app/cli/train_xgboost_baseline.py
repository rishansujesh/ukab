from __future__ import annotations

import argparse
from datetime import date

from ukab.app.services.phase4_xgboost_model import XGBoostTrainOptions, train_xgboost_baseline


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XGBoost baseline model.")
    parser.add_argument("--start-date", type=_parse_date, default=date(2013, 1, 1))
    parser.add_argument("--end-date", type=_parse_date, default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output-dir", type=str, default="artifacts/models/xgboost_baseline")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--max-depth", type=int, default=3)
    return parser.parse_args()


def _fmt(v: float | None) -> str:
    return "na" if v is None else f"{v:.6f}"


def main() -> int:
    args = _parse_args()
    result = train_xgboost_baseline(
        XGBoostTrainOptions(
            start_date=args.start_date,
            end_date=args.end_date,
            test_size=args.test_size,
            output_dir=args.output_dir,
            overwrite=bool(args.overwrite),
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
        )
    )
    train = result["train_metrics_examples"]
    test = result["test_metrics_examples"]
    bout = result["test_metrics_bout_level"]
    ref = result["logistic_baseline_reference"]

    print("XGBOOST_BASELINE_TRAINING_DONE")
    print(f"original_modeling_rows={result['original_modeling_rows']}")
    print(f"train_bouts={result['train_bouts']}")
    print(f"test_bouts={result['test_bouts']}")
    print(f"train_examples_after_mirroring={result['train_examples_after_mirroring']}")
    print(f"test_examples_after_mirroring={result['test_examples_after_mirroring']}")
    print(f"pairwise_mirroring_enabled={result['pairwise_mirroring_enabled']}")
    print(f"neutral_orientation_enabled={result['neutral_orientation_enabled']}")
    print(f"neutral_orientation_rule={result['neutral_orientation_rule']}")
    print(f"train_date_min={result['train_date_min']}")
    print(f"train_date_max={result['train_date_max']}")
    print(f"test_date_min={result['test_date_min']}")
    print(f"test_date_max={result['test_date_max']}")
    print(
        "canonical_label_positive_rate_train_original_bouts="
        f"{_fmt(result['canonical_label_positive_rate_train_original_bouts'])}"
    )
    print(
        "canonical_label_positive_rate_test_original_bouts="
        f"{_fmt(result['canonical_label_positive_rate_test_original_bouts'])}"
    )
    print(
        "neutral_label_positive_rate_train_original_bouts="
        f"{_fmt(result['neutral_label_positive_rate_train_original_bouts'])}"
    )
    print(
        "neutral_label_positive_rate_test_original_bouts="
        f"{_fmt(result['neutral_label_positive_rate_test_original_bouts'])}"
    )
    print(f"train_positive_rate={_fmt(result['train_positive_rate'])}")
    print(f"test_positive_rate={_fmt(result['test_positive_rate'])}")
    print(f"features_used={result['features_used']}")
    print(f"train_accuracy={_fmt(train['accuracy'])}")
    print(f"test_accuracy={_fmt(test['accuracy'])}")
    print(f"train_log_loss={_fmt(train['log_loss'])}")
    print(f"test_log_loss={_fmt(test['log_loss'])}")
    print(f"train_brier={_fmt(train['brier_score'])}")
    print(f"test_brier={_fmt(test['brier_score'])}")
    print(f"train_auc={_fmt(train['roc_auc'])}")
    print(f"test_auc={_fmt(test['roc_auc'])}")
    print(f"majority_baseline_test_accuracy={_fmt(test['majority_baseline_accuracy'])}")
    print(f"bout_level_test_accuracy={_fmt(bout['bout_level_test_accuracy'])}")
    print(f"bout_level_test_log_loss={_fmt(bout['bout_level_test_log_loss'])}")
    print(f"bout_level_test_brier={_fmt(bout['bout_level_test_brier'])}")
    print(f"bout_level_test_auc={_fmt(bout['bout_level_test_auc'])}")
    print(
        "bout_level_neutral_majority_baseline_accuracy="
        f"{_fmt(bout['bout_level_neutral_majority_baseline_accuracy'])}"
    )
    print(
        "neutral_label_positive_rate_test="
        f"{_fmt(bout['neutral_label_positive_rate_test'])}"
    )
    print(
        "bout_level_canonical_winner_biased_majority_baseline_accuracy_diagnostic="
        f"{_fmt(bout['bout_level_canonical_winner_biased_majority_baseline_accuracy_diagnostic'])}"
    )
    print(f"logistic_baseline_test_log_loss={_fmt(ref['test_log_loss'])}")
    print(f"logistic_baseline_test_brier={_fmt(ref['test_brier'])}")
    print(f"logistic_baseline_test_auc={_fmt(ref['test_auc'])}")
    print(f"metrics_path={result['metrics_path']}")
    print(f"model_path={result['model_path']}")
    print(f"predictions_examples_path={result['predictions_examples_path']}")
    print(f"predictions_bout_level_path={result['predictions_bout_level_path']}")
    print(f"report_path={result['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
