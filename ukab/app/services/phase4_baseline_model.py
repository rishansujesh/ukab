from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import joblib
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import ukab.app.services.phase4_dataset as phase4_dataset
from ukab.app.services.phase4_dataset import (
    binary_metrics,
    build_pairwise_examples,
    compute_bout_level_metrics,
    date_range,
    label_balance,
    load_dataset,
    to_matrix,
    write_bout_level_predictions_csv,
    write_example_predictions_csv,
)
from ukab.app.services.phase4_dataset import (
    split_rows as _split_rows,
)

# Backward-compatible aliases for existing tests.
_build_pairwise_examples = build_pairwise_examples
_mirror_row = phase4_dataset.mirror_row


@dataclass
class BaselineTrainOptions:
    start_date: date
    end_date: date | None
    test_size: float
    output_dir: str
    overwrite: bool


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _top_coefficients(
    feature_columns: list[str], coeffs: list[float], n: int = 12
) -> dict[str, list[dict[str, Any]]]:
    pairs = list(zip(feature_columns, coeffs, strict=True))
    top_pos = sorted(pairs, key=lambda x: x[1], reverse=True)[:n]
    top_neg = sorted(pairs, key=lambda x: x[1])[:n]
    return {
        "top_positive": [{"feature": name, "coefficient": float(val)} for name, val in top_pos],
        "top_negative": [{"feature": name, "coefficient": float(val)} for name, val in top_neg],
    }


def train_baseline_logistic(options: BaselineTrainOptions) -> dict[str, Any]:
    if options.test_size <= 0.0 or options.test_size >= 0.5:
        raise ValueError("--test-size must be > 0 and < 0.5")
    dataset = load_dataset(start_date=options.start_date, end_date=options.end_date)
    train_bouts_rows, test_bouts_rows = _split_rows(dataset.rows, test_size=options.test_size)
    if train_bouts_rows[-1]["event_date"] > test_bouts_rows[0]["event_date"]:
        raise RuntimeError("Chronological split failed.")

    train_examples = build_pairwise_examples(train_bouts_rows)
    test_examples = build_pairwise_examples(test_bouts_rows)
    train_bal = label_balance(train_bouts_rows)
    test_bal = label_balance(test_bouts_rows)
    x_train, y_train = to_matrix(train_examples, dataset.feature_columns)
    x_test, y_test = to_matrix(test_examples, dataset.feature_columns)

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, solver="lbfgs")),
        ]
    )
    pipeline.fit(x_train, y_train)

    train_prob = pipeline.predict_proba(x_train)[:, 1]
    test_prob = pipeline.predict_proba(x_test)[:, 1]
    train_pred = (train_prob >= 0.5).astype(int)
    test_pred = (test_prob >= 0.5).astype(int)

    train_metrics = binary_metrics(y_train, train_prob, train_pred)
    test_metrics = binary_metrics(y_test, test_prob, test_pred)
    bout_level_metrics, bout_level_rows = compute_bout_level_metrics(
        test_original_rows=test_bouts_rows,
        test_examples=test_examples,
        test_probs=test_prob,
    )

    top = _top_coefficients(dataset.feature_columns, list(pipeline.named_steps["clf"].coef_[0]))

    out = Path(options.output_dir)
    if out.exists() and any(out.iterdir()) and not options.overwrite:
        raise FileExistsError("Output dir not empty; pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.joblib"
    metrics_path = out / "metrics.json"
    features_path = out / "feature_columns.json"
    examples_path = out / "test_predictions_examples.csv"
    bout_path = out / "test_predictions_bout_level.csv"
    report_path = out / "report.md"

    joblib.dump(pipeline, model_path)
    _write_json(features_path, {"feature_columns": dataset.feature_columns})
    write_example_predictions_csv(examples_path, test_examples, test_prob, test_pred)
    write_bout_level_predictions_csv(bout_path, bout_level_rows)

    metrics_payload: dict[str, Any] = {
        "modeling_window": {
            "start_date": str(options.start_date),
            "end_date": str(options.end_date) if options.end_date is not None else None,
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
        "top_coefficients": top,
    }
    _write_json(metrics_path, metrics_payload)
    report_path.write_text(
        "\n".join(
            [
                "# Baseline Logistic Regression (Pairwise Mirroring)",
                "",
                "- canonical bouts fighter_a ordering is winner-biased in current data.",
                "- canonical ingestion tables are unchanged; this fix is training-time only.",
                "- Phase 3 remains canonical A-minus-B; Phase 4 makes symmetric examples.",
                "- neutral_orientation_enabled: True (alphabetical_full_name)",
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
        "feature_columns": dataset.feature_columns,
        "train_metrics_examples": train_metrics,
        "test_metrics_examples": test_metrics,
        "test_metrics_bout_level": bout_level_metrics,
        "top_coefficients": top,
        "metrics_path": str(metrics_path),
        "model_path": str(model_path),
        "predictions_examples_path": str(examples_path),
        "predictions_bout_level_path": str(bout_path),
        "feature_columns_path": str(features_path),
        "report_path": str(report_path),
    }
