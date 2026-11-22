from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

from ukab.app.services.phase4_dataset import (
    binary_metrics,
    build_pairwise_examples,
    compute_bout_level_metrics,
    date_range,
    label_balance,
    load_dataset,
    split_rows_train_cal_test,
    to_matrix,
)


@dataclass
class XGBoostCalibratedTrainOptions:
    start_date: date
    end_date: date | None
    output_dir: str
    overwrite: bool
    calibration_method: str
    train_frac: float
    calibration_frac: float
    n_estimators: int
    learning_rate: float
    max_depth: int


class _SigmoidCalibrator:
    def __init__(self) -> None:
        self._model = LogisticRegression(max_iter=1000, solver="lbfgs")

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "_SigmoidCalibrator":
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        self._model.fit(logits, labels)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        return cast(np.ndarray, self._model.predict_proba(logits)[:, 1])


def _get_xgb_classifier() -> Any:
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "XGBoost is unavailable in this environment. "
            "On macOS this often requires libomp (`brew install libomp`)."
        ) from exc
    return XGBClassifier


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def _extended_binary_metrics(
    y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray
) -> dict[str, Any]:
    base = binary_metrics(y_true, probs, preds)
    base["precision"] = float(precision_score(y_true, preds, zero_division=0))
    base["recall"] = float(recall_score(y_true, preds, zero_division=0))
    base["f1_score"] = float(f1_score(y_true, preds, zero_division=0))
    return base


def _fit_calibrator(method: str, probs: np.ndarray, labels: np.ndarray) -> Any:
    if method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(probs, labels)
        return calibrator
    if method == "sigmoid":
        return _SigmoidCalibrator().fit(probs, labels)
    raise ValueError("Unsupported calibration method. Use isotonic or sigmoid.")


def _apply_calibrator(calibrator: Any, method: str, probs: np.ndarray) -> np.ndarray:
    if method == "isotonic":
        return np.asarray(calibrator.predict(probs), dtype=float)
    return np.asarray(calibrator.predict(probs), dtype=float)


def _reliability_rows(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> tuple[list[dict[str, Any]], float, float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(len(labels))
    rows: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count == 0:
            mean_pred = 0.0
            obs_rate = 0.0
            abs_err = 0.0
        else:
            mean_pred = float(np.mean(probs[mask]))
            obs_rate = float(np.mean(labels[mask]))
            abs_err = abs(mean_pred - obs_rate)
        weight = (float(count) / total) if total > 0 else 0.0
        ece += weight * abs_err
        mce = max(mce, abs_err)
        rows.append(
            {
                "bin_index": idx,
                "bin_lower": lo,
                "bin_upper": hi,
                "count": count,
                "mean_predicted_probability": mean_pred,
                "observed_win_rate": obs_rate,
                "calibration_error_abs": abs_err,
            }
        )
    return rows, float(ece), float(mce)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_example_predictions(
    path: Path,
    rows: list[dict[str, Any]],
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
) -> None:
    fields = [
        "bout_id",
        "event_date",
        "model_fighter_a_id",
        "model_fighter_b_id",
        "model_fighter_a_name",
        "model_fighter_b_name",
        "orientation",
        "label",
        "raw_probability_model_fighter_a_win",
        "calibrated_probability_model_fighter_a_win",
        "raw_predicted_label",
        "calibrated_predicted_label",
        "was_flipped_from_canonical",
    ]
    output_rows: list[dict[str, Any]] = []
    for row, raw_prob, cal_prob in zip(rows, raw_probs, cal_probs, strict=True):
        output_rows.append(
            {
                "bout_id": row["bout_id"],
                "event_date": row["event_date"],
                "model_fighter_a_id": row["model_fighter_a_id"],
                "model_fighter_b_id": row["model_fighter_b_id"],
                "model_fighter_a_name": row["model_fighter_a_name"],
                "model_fighter_b_name": row["model_fighter_b_name"],
                "orientation": row["orientation"],
                "label": int(row["label_model_fighter_a_win"]),
                "raw_probability_model_fighter_a_win": float(raw_prob),
                "calibrated_probability_model_fighter_a_win": float(cal_prob),
                "raw_predicted_label": int(raw_prob >= 0.5),
                "calibrated_predicted_label": int(cal_prob >= 0.5),
                "was_flipped_from_canonical": bool(row["was_flipped_from_canonical"]),
            }
        )
    _write_csv(path, output_rows, fields)


def _build_bout_level_rows(
    test_original_rows: list[dict[str, Any]],
    test_examples: list[dict[str, Any]],
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
) -> list[dict[str, Any]]:
    raw_keyed: dict[tuple[int, str], float] = {}
    cal_keyed: dict[tuple[int, str], float] = {}
    for row, raw_prob, cal_prob in zip(test_examples, raw_probs, cal_probs, strict=True):
        key = (int(row["bout_id"]), str(row["orientation"]))
        raw_keyed[key] = float(raw_prob)
        cal_keyed[key] = float(cal_prob)

    rows: list[dict[str, Any]] = []
    for row in test_original_rows:
        bid = int(row["bout_id"])
        p_raw_original = raw_keyed[(bid, "neutral_original")]
        p_raw_mirrored = raw_keyed[(bid, "neutral_mirrored")]
        p_raw_adj = (p_raw_original + (1.0 - p_raw_mirrored)) / 2.0
        p_cal_original = cal_keyed[(bid, "neutral_original")]
        p_cal_mirrored = cal_keyed[(bid, "neutral_mirrored")]
        p_cal_adj = (p_cal_original + (1.0 - p_cal_mirrored)) / 2.0
        rows.append(
            {
                "bout_id": bid,
                "event_date": row["event_date"],
                "model_fighter_a_id": row["model_fighter_a_id"],
                "model_fighter_b_id": row["model_fighter_b_id"],
                "model_fighter_a_name": row["model_fighter_a_name"],
                "model_fighter_b_name": row["model_fighter_b_name"],
                "label_model_fighter_a_win": int(row["label_model_fighter_a_win"]),
                "p_raw_neutral_original": p_raw_original,
                "p_raw_neutral_mirrored": p_raw_mirrored,
                "p_raw_model_fighter_a_win_symmetry_adjusted": p_raw_adj,
                "p_calibrated_neutral_original": p_cal_original,
                "p_calibrated_neutral_mirrored": p_cal_mirrored,
                "p_calibrated_model_fighter_a_win_symmetry_adjusted": p_cal_adj,
                "raw_predicted_label": int(p_raw_adj >= 0.5),
                "calibrated_predicted_label": int(p_cal_adj >= 0.5),
                "was_flipped_from_canonical": bool(row["was_flipped_from_canonical"]),
            }
        )
    return rows


def _write_bout_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "bout_id",
        "event_date",
        "model_fighter_a_id",
        "model_fighter_b_id",
        "model_fighter_a_name",
        "model_fighter_b_name",
        "label_model_fighter_a_win",
        "p_raw_neutral_original",
        "p_raw_neutral_mirrored",
        "p_raw_model_fighter_a_win_symmetry_adjusted",
        "p_calibrated_neutral_original",
        "p_calibrated_neutral_mirrored",
        "p_calibrated_model_fighter_a_win_symmetry_adjusted",
        "raw_predicted_label",
        "calibrated_predicted_label",
        "was_flipped_from_canonical",
    ]
    _write_csv(path, rows, fields)


def _with_ece_mce(metrics: dict[str, Any], probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    rows, ece, mce = _reliability_rows(probs=probs, labels=labels)
    out = dict(metrics)
    out["ece"] = ece
    out["mce"] = mce
    out["reliability_rows"] = rows
    return out


def train_xgboost_calibrated(options: XGBoostCalibratedTrainOptions) -> dict[str, Any]:
    if options.train_frac <= 0 or options.calibration_frac <= 0:
        raise ValueError("train_frac and calibration_frac must be > 0.")
    if options.train_frac + options.calibration_frac >= 1.0:
        raise ValueError("train_frac + calibration_frac must be < 1.0.")

    dataset = load_dataset(start_date=options.start_date, end_date=options.end_date)
    train_rows, calibration_rows, test_rows = split_rows_train_cal_test(
        dataset.rows,
        train_frac=options.train_frac,
        calibration_frac=options.calibration_frac,
    )

    if train_rows[-1]["event_date"] > calibration_rows[0]["event_date"]:
        raise RuntimeError("Chronological split failed (train/calibration).")
    if calibration_rows[-1]["event_date"] > test_rows[0]["event_date"]:
        raise RuntimeError("Chronological split failed (calibration/test).")
    train_ids = {int(r["bout_id"]) for r in train_rows}
    cal_ids = {int(r["bout_id"]) for r in calibration_rows}
    test_ids = {int(r["bout_id"]) for r in test_rows}
    if train_ids & cal_ids or train_ids & test_ids or cal_ids & test_ids:
        raise RuntimeError("Bout leakage detected across train/calibration/test splits.")

    train_examples = build_pairwise_examples(train_rows)
    calibration_examples = build_pairwise_examples(calibration_rows)
    test_examples = build_pairwise_examples(test_rows)
    train_bal = label_balance(train_rows)
    calibration_bal = label_balance(calibration_rows)
    test_bal = label_balance(test_rows)

    x_train, y_train = to_matrix(train_examples, dataset.feature_columns)
    x_cal, y_cal = to_matrix(calibration_examples, dataset.feature_columns)
    x_test, y_test = to_matrix(test_examples, dataset.feature_columns)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_train = imputer.fit_transform(x_train)
    x_cal = imputer.transform(x_cal)
    x_test = imputer.transform(x_test)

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

    raw_train_prob = np.asarray(model.predict_proba(x_train)[:, 1], dtype=float)
    raw_cal_prob = np.asarray(model.predict_proba(x_cal)[:, 1], dtype=float)
    raw_test_prob = np.asarray(model.predict_proba(x_test)[:, 1], dtype=float)

    calibrator = _fit_calibrator(options.calibration_method, raw_cal_prob, y_cal)
    cal_train_prob = _apply_calibrator(calibrator, options.calibration_method, raw_train_prob)
    cal_test_prob = _apply_calibrator(calibrator, options.calibration_method, raw_test_prob)

    raw_train_pred = (raw_train_prob >= 0.5).astype(int)
    raw_test_pred = (raw_test_prob >= 0.5).astype(int)
    cal_train_pred = (cal_train_prob >= 0.5).astype(int)
    cal_test_pred = (cal_test_prob >= 0.5).astype(int)

    raw_train_metrics = _extended_binary_metrics(y_train, raw_train_prob, raw_train_pred)
    raw_test_metrics = _extended_binary_metrics(y_test, raw_test_prob, raw_test_pred)
    cal_train_metrics = _extended_binary_metrics(y_train, cal_train_prob, cal_train_pred)
    cal_test_metrics = _extended_binary_metrics(y_test, cal_test_prob, cal_test_pred)

    raw_bout_metrics, _ = compute_bout_level_metrics(
        test_original_rows=test_rows, test_examples=test_examples, test_probs=raw_test_prob
    )
    cal_bout_metrics, _ = compute_bout_level_metrics(
        test_original_rows=test_rows, test_examples=test_examples, test_probs=cal_test_prob
    )

    bout_rows = _build_bout_level_rows(
        test_original_rows=test_rows,
        test_examples=test_examples,
        raw_probs=raw_test_prob,
        cal_probs=cal_test_prob,
    )
    y_test_bout = np.array([int(r["label_model_fighter_a_win"]) for r in bout_rows], dtype=int)
    raw_test_bout_prob = np.array(
        [float(r["p_raw_model_fighter_a_win_symmetry_adjusted"]) for r in bout_rows], dtype=float
    )
    cal_test_bout_prob = np.array(
        [float(r["p_calibrated_model_fighter_a_win_symmetry_adjusted"]) for r in bout_rows],
        dtype=float,
    )
    raw_bout_extended = _extended_binary_metrics(
        y_test_bout, raw_test_bout_prob, (raw_test_bout_prob >= 0.5).astype(int)
    )
    cal_bout_extended = _extended_binary_metrics(
        y_test_bout, cal_test_bout_prob, (cal_test_bout_prob >= 0.5).astype(int)
    )
    raw_bout_extended["bout_level_neutral_majority_baseline_accuracy"] = raw_bout_metrics[
        "bout_level_neutral_majority_baseline_accuracy"
    ]
    cal_bout_extended["bout_level_neutral_majority_baseline_accuracy"] = cal_bout_metrics[
        "bout_level_neutral_majority_baseline_accuracy"
    ]
    raw_bout_extended["neutral_label_positive_rate_test"] = raw_bout_metrics[
        "neutral_label_positive_rate_test"
    ]
    cal_bout_extended["neutral_label_positive_rate_test"] = cal_bout_metrics[
        "neutral_label_positive_rate_test"
    ]

    raw_test_metrics_with_rel = _with_ece_mce(raw_test_metrics, raw_test_prob, y_test)
    cal_test_metrics_with_rel = _with_ece_mce(cal_test_metrics, cal_test_prob, y_test)
    raw_bout_with_rel = _with_ece_mce(raw_bout_extended, raw_test_bout_prob, y_test_bout)
    cal_bout_with_rel = _with_ece_mce(cal_bout_extended, cal_test_bout_prob, y_test_bout)

    out = Path(options.output_dir)
    if out.exists() and any(out.iterdir()) and not options.overwrite:
        raise FileExistsError("Output dir not empty; pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)

    base_model_path = out / "base_model.json"
    calibrator_path = out / "calibrator.joblib"
    metrics_path = out / "metrics.json"
    feature_columns_path = out / "feature_columns.json"
    examples_path = out / "test_predictions_examples.csv"
    bout_path = out / "test_predictions_bout_level.csv"
    report_path = out / "report.md"

    rel_examples_raw_path = out / "reliability_examples_raw.csv"
    rel_examples_cal_path = out / "reliability_examples_calibrated.csv"
    rel_bout_raw_path = out / "reliability_bout_level_raw.csv"
    rel_bout_cal_path = out / "reliability_bout_level_calibrated.csv"

    model.save_model(base_model_path)
    joblib.dump(calibrator, calibrator_path)
    joblib.dump(imputer, out / "imputer.joblib")
    _write_json(feature_columns_path, {"feature_columns": dataset.feature_columns})
    _write_example_predictions(examples_path, test_examples, raw_test_prob, cal_test_prob)
    _write_bout_predictions(bout_path, bout_rows)

    _write_csv(
        rel_examples_raw_path,
        raw_test_metrics_with_rel["reliability_rows"],
        [
            "bin_index",
            "bin_lower",
            "bin_upper",
            "count",
            "mean_predicted_probability",
            "observed_win_rate",
            "calibration_error_abs",
        ],
    )
    _write_csv(
        rel_examples_cal_path,
        cal_test_metrics_with_rel["reliability_rows"],
        [
            "bin_index",
            "bin_lower",
            "bin_upper",
            "count",
            "mean_predicted_probability",
            "observed_win_rate",
            "calibration_error_abs",
        ],
    )
    _write_csv(
        rel_bout_raw_path,
        raw_bout_with_rel["reliability_rows"],
        [
            "bin_index",
            "bin_lower",
            "bin_upper",
            "count",
            "mean_predicted_probability",
            "observed_win_rate",
            "calibration_error_abs",
        ],
    )
    _write_csv(
        rel_bout_cal_path,
        cal_bout_with_rel["reliability_rows"],
        [
            "bin_index",
            "bin_lower",
            "bin_upper",
            "count",
            "mean_predicted_probability",
            "observed_win_rate",
            "calibration_error_abs",
        ],
    )

    metrics_payload: dict[str, Any] = {
        "modeling_window": {
            "start_date": str(options.start_date),
            "end_date": str(options.end_date) if options.end_date is not None else None,
        },
        "calibration_method": options.calibration_method,
        "split": {"train_frac": options.train_frac, "calibration_frac": options.calibration_frac},
        "neutral_orientation_enabled": True,
        "pairwise_mirroring_enabled": True,
        "rows": {
            "original_modeling_rows": len(dataset.rows),
            "train_bouts": len(train_rows),
            "calibration_bouts": len(calibration_rows),
            "test_bouts": len(test_rows),
            "train_examples_after_mirroring": len(train_examples),
            "calibration_examples_after_mirroring": len(calibration_examples),
            "test_examples_after_mirroring": len(test_examples),
        },
        "date_ranges": {
            "train_date_min": date_range(train_rows)[0],
            "train_date_max": date_range(train_rows)[1],
            "calibration_date_min": date_range(calibration_rows)[0],
            "calibration_date_max": date_range(calibration_rows)[1],
            "test_date_min": date_range(test_rows)[0],
            "test_date_max": date_range(test_rows)[1],
        },
        "label_balance_diagnostics": {
            "canonical_label_positive_rate_train_original_bouts": train_bal[
                "canonical_label_positive_rate"
            ],
            "canonical_label_positive_rate_calibration_original_bouts": calibration_bal[
                "canonical_label_positive_rate"
            ],
            "canonical_label_positive_rate_test_original_bouts": test_bal[
                "canonical_label_positive_rate"
            ],
            "neutral_label_positive_rate_train_original_bouts": train_bal[
                "neutral_label_positive_rate"
            ],
            "neutral_label_positive_rate_calibration_original_bouts": calibration_bal[
                "neutral_label_positive_rate"
            ],
            "neutral_label_positive_rate_test_original_bouts": test_bal[
                "neutral_label_positive_rate"
            ],
            "train_positive_rate": raw_train_metrics["positive_class_rate"],
            "calibration_positive_rate": float(np.mean(y_cal)),
            "test_positive_rate": raw_test_metrics["positive_class_rate"],
        },
        "features_used": len(dataset.feature_columns),
        "raw_train_metrics_examples": raw_train_metrics,
        "raw_test_metrics_examples": raw_test_metrics_with_rel,
        "calibrated_train_metrics_examples": cal_train_metrics,
        "calibrated_test_metrics_examples": cal_test_metrics_with_rel,
        "raw_test_metrics_bout_level": raw_bout_with_rel,
        "calibrated_test_metrics_bout_level": cal_bout_with_rel,
    }
    _write_json(metrics_path, metrics_payload)

    report_path.write_text(
        "\n".join(
            [
                "# XGBoost Calibrated",
                "",
                f"- calibration_method: {options.calibration_method}",
                f"- raw_test_log_loss: {raw_test_metrics_with_rel['log_loss']:.6f}",
                f"- calibrated_test_log_loss: {cal_test_metrics_with_rel['log_loss']:.6f}",
                f"- raw_test_brier: {raw_test_metrics_with_rel['brier_score']:.6f}",
                f"- calibrated_test_brier: {cal_test_metrics_with_rel['brier_score']:.6f}",
                f"- raw_test_ece: {raw_test_metrics_with_rel['ece']:.6f}",
                f"- calibrated_test_ece: {cal_test_metrics_with_rel['ece']:.6f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "calibration_method": options.calibration_method,
        "original_modeling_rows": len(dataset.rows),
        "train_bouts": len(train_rows),
        "calibration_bouts": len(calibration_rows),
        "test_bouts": len(test_rows),
        "train_examples_after_mirroring": len(train_examples),
        "calibration_examples_after_mirroring": len(calibration_examples),
        "test_examples_after_mirroring": len(test_examples),
        "neutral_orientation_enabled": True,
        "pairwise_mirroring_enabled": True,
        "train_date_min": date_range(train_rows)[0],
        "train_date_max": date_range(train_rows)[1],
        "calibration_date_min": date_range(calibration_rows)[0],
        "calibration_date_max": date_range(calibration_rows)[1],
        "test_date_min": date_range(test_rows)[0],
        "test_date_max": date_range(test_rows)[1],
        "features_used": len(dataset.feature_columns),
        "raw_test_metrics_examples": raw_test_metrics_with_rel,
        "calibrated_test_metrics_examples": cal_test_metrics_with_rel,
        "raw_test_metrics_bout_level": raw_bout_with_rel,
        "calibrated_test_metrics_bout_level": cal_bout_with_rel,
        "metrics_path": str(metrics_path),
        "base_model_path": str(base_model_path),
        "calibrator_path": str(calibrator_path),
        "predictions_examples_path": str(examples_path),
        "predictions_bout_level_path": str(bout_path),
        "report_path": str(report_path),
    }
