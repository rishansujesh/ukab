from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from ukab.app.services.phase4_dataset import (
    binary_metrics,
    build_pairwise_examples,
    compute_bout_level_metrics,
    date_range,
    label_balance,
    load_dataset,
    split_rows,
    to_matrix,
    write_bout_level_predictions_csv,
    write_example_predictions_csv,
)


@dataclass
class XGBoostTrainOptions:
    start_date: date
    end_date: date | None
    test_size: float
    output_dir: str
    overwrite: bool
    n_estimators: int
    learning_rate: float
    max_depth: int


_LOGISTIC_BASELINE_REFERENCE = {
    "test_log_loss": 0.648596,
    "test_brier": 0.228621,
    "test_auc": 0.668452,
    "bout_level_test_log_loss": 0.648596,
    "bout_level_test_brier": 0.228621,
    "bout_level_test_auc": 0.628774,
}


def _get_xgb_classifier() -> Any:
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # pragma: no cover - env/runtime dependent
        raise RuntimeError(
            "XGBoost is unavailable in this environment. "
            "On macOS this often requires libomp (`brew install libomp`)."
        ) from exc
    return XGBClassifier


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def train_xgboost_baseline(options: XGBoostTrainOptions) -> dict[str, Any]:
    if options.test_size <= 0.0 or options.test_size >= 0.5:
        raise ValueError("--test-size must be > 0 and < 0.5")

    dataset = load_dataset(start_date=options.start_date, end_date=options.end_date)
    train_bouts_rows, test_bouts_rows = split_rows(dataset.rows, test_size=options.test_size)
    if train_bouts_rows[-1]["event_date"] > test_bouts_rows[0]["event_date"]:
        raise RuntimeError("Chronological split failed.")

    train_examples = build_pairwise_examples(train_bouts_rows)
    test_examples = build_pairwise_examples(test_bouts_rows)
    train_bal = label_balance(train_bouts_rows)
    test_bal = label_balance(test_bouts_rows)
    x_train, y_train = to_matrix(train_examples, dataset.feature_columns)
    x_test, y_test = to_matrix(test_examples, dataset.feature_columns)

    XGBClassifier = _get_xgb_classifier()
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=options.n_estimators,
        learning_rate=options.learning_rate,
        max_depth=options.max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    train_prob = model.predict_proba(x_train)[:, 1]
    test_prob = model.predict_proba(x_test)[:, 1]
    train_pred = (train_prob >= 0.5).astype(int)
    test_pred = (test_prob >= 0.5).astype(int)
    train_metrics = binary_metrics(y_train, train_prob, train_pred)
    test_metrics = binary_metrics(y_test, test_prob, test_pred)
    bout_level_metrics, bout_level_rows = compute_bout_level_metrics(
        test_original_rows=test_bouts_rows,
        test_examples=test_examples,
        test_probs=test_prob,
    )

    out = Path(options.output_dir)
    if out.exists() and any(out.iterdir()) and not options.overwrite:
        raise FileExistsError("Output dir not empty; pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)

    model_path = out / "model.json"
    metrics_path = out / "metrics.json"
    features_path = out / "feature_columns.json"
    examples_path = out / "test_predictions_examples.csv"
    bout_path = out / "test_predictions_bout_level.csv"
    report_path = out / "report.md"

    model.save_model(model_path)
    _write_json(features_path, {"feature_columns": dataset.feature_columns})
    write_example_predictions_csv(examples_path, test_examples, test_prob, test_pred)
    write_bout_level_predictions_csv(bout_path, bout_level_rows)

    importances = model.feature_importances_
    pairs = sorted(
        zip(dataset.feature_columns, importances, strict=True),
        key=lambda x: x[1],
        reverse=True,
    )
    top_importances = [{"feature": n, "importance": float(v)} for n, v in pairs[:15]]

    metrics_payload: dict[str, Any] = {
        "modeling_window": {
            "start_date": str(options.start_date),
            "end_date": str(options.end_date) if options.end_date is not None else None,
        },
        "xgboost_params": {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "n_estimators": options.n_estimators,
            "learning_rate": options.learning_rate,
            "max_depth": options.max_depth,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
        },
        "pairwise_mirroring_enabled": True,
        "neutral_orientation_enabled": True,
        "neutral_orientation_rule": "alphabetical_full_name",
        "rows": {
            "original_modeling_rows": len(dataset.rows),
            "train_bouts": len(train_bouts_rows),
            "test_bouts": len(test_bouts_rows),
            "train_examples_after_mirroring": len(train_examples),
            "test_examples_after_mirroring": len(test_examples),
        },
        "date_ranges": {
            "train_date_min": date_range(train_bouts_rows)[0],
            "train_date_max": date_range(train_bouts_rows)[1],
            "test_date_min": date_range(test_bouts_rows)[0],
            "test_date_max": date_range(test_bouts_rows)[1],
        },
        "train_metrics_examples": train_metrics,
        "test_metrics_examples": test_metrics,
        "test_metrics_bout_level": bout_level_metrics,
        "label_balance_diagnostics": {
            "canonical_label_positive_rate_train_original_bouts": train_bal[
                "canonical_label_positive_rate"
            ],
            "canonical_label_positive_rate_test_original_bouts": test_bal[
                "canonical_label_positive_rate"
            ],
            "neutral_label_positive_rate_train_original_bouts": train_bal[
                "neutral_label_positive_rate"
            ],
            "neutral_label_positive_rate_test_original_bouts": test_bal[
                "neutral_label_positive_rate"
            ],
            "mirrored_train_positive_rate": train_metrics["positive_class_rate"],
            "mirrored_test_positive_rate": test_metrics["positive_class_rate"],
        },
        "features_used": len(dataset.feature_columns),
        "top_feature_importances": top_importances,
        "logistic_baseline_reference": _LOGISTIC_BASELINE_REFERENCE,
    }
    _write_json(metrics_path, metrics_payload)
    report_path.write_text(
        "\n".join(
            [
                "# XGBoost Baseline (Pairwise Mirroring)",
                "",
                "- Canonical fighter ordering bias is handled",
                "- at training time with mirrored pairs.",
                f"- features_used: {len(dataset.feature_columns)}",
                f"- test_log_loss: {test_metrics['log_loss']:.6f}",
                "- logistic_baseline_test_log_loss: "
                f"{_LOGISTIC_BASELINE_REFERENCE['test_log_loss']:.6f}",
                "",
                "## Top Feature Importances",
                "",
                *[
                    f"- {item['feature']}: {item['importance']:.6f}"
                    for item in top_importances
                ],
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "original_modeling_rows": len(dataset.rows),
        "train_bouts": len(train_bouts_rows),
        "test_bouts": len(test_bouts_rows),
        "train_examples_after_mirroring": len(train_examples),
        "test_examples_after_mirroring": len(test_examples),
        "pairwise_mirroring_enabled": True,
        "neutral_orientation_enabled": True,
        "neutral_orientation_rule": "alphabetical_full_name",
        "train_date_min": date_range(train_bouts_rows)[0],
        "train_date_max": date_range(train_bouts_rows)[1],
        "test_date_min": date_range(test_bouts_rows)[0],
        "test_date_max": date_range(test_bouts_rows)[1],
        "neutral_label_positive_rate_train_original_bouts": train_bal[
            "neutral_label_positive_rate"
        ],
        "neutral_label_positive_rate_test_original_bouts": test_bal[
            "neutral_label_positive_rate"
        ],
        "canonical_label_positive_rate_train_original_bouts": train_bal[
            "canonical_label_positive_rate"
        ],
        "canonical_label_positive_rate_test_original_bouts": test_bal[
            "canonical_label_positive_rate"
        ],
        "train_positive_rate": train_metrics["positive_class_rate"],
        "test_positive_rate": test_metrics["positive_class_rate"],
        "features_used": len(dataset.feature_columns),
        "train_metrics_examples": train_metrics,
        "test_metrics_examples": test_metrics,
        "test_metrics_bout_level": bout_level_metrics,
        "logistic_baseline_reference": _LOGISTIC_BASELINE_REFERENCE,
        "metrics_path": str(metrics_path),
        "model_path": str(model_path),
        "predictions_examples_path": str(examples_path),
        "predictions_bout_level_path": str(bout_path),
        "report_path": str(report_path),
    }
