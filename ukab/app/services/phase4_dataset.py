from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sqlalchemy import Boolean, Float, Integer, func, select
from sqlalchemy.orm import aliased

from ukab.app.core.sa_db import get_engine
from ukab.app.models.bout import Bout
from ukab.app.models.bout_training_feature import BoutTrainingFeature
from ukab.app.models.fighter import Fighter

EXCLUDED_FEATURE_COLUMNS = {
    "id",
    "bout_id",
    "event_id",
    "fighter_a_id",
    "fighter_b_id",
    "event_date",
    "label_fighter_a_win",
}

SWAP_KEYS = [
    ("fighter_a_prior_bouts_count", "fighter_b_prior_bouts_count"),
    ("fighter_a_prior_ufc_minutes", "fighter_b_prior_ufc_minutes"),
    ("fighter_a_debut_flag", "fighter_b_debut_flag"),
    ("a_td_offense_x_b_td_defense", "b_td_offense_x_a_td_defense"),
    ("a_striking_x_b_striking_defense", "b_striking_x_a_striking_defense"),
]


@dataclass
class PreparedDataset:
    rows: list[dict[str, Any]]
    feature_columns: list[str]


def _normalize_name(value: str) -> str:
    return " ".join(value.strip().lower().split())


def feature_columns() -> list[str]:
    cols: list[str] = []
    for column in BoutTrainingFeature.__table__.columns:
        if column.name in EXCLUDED_FEATURE_COLUMNS:
            continue
        if isinstance(column.type, (Integer, Float, Boolean)):
            cols.append(column.name)
    return cols


def _neutralize_row(canonical_row: dict[str, Any], cols: list[str]) -> dict[str, Any]:
    row = dict(canonical_row)
    a_name = str(row["canonical_fighter_a_name"])
    b_name = str(row["canonical_fighter_b_name"])
    a_norm = _normalize_name(a_name)
    b_norm = _normalize_name(b_name)
    a_id = int(row["canonical_fighter_a_id"])
    b_id = int(row["canonical_fighter_b_id"])
    canonical_label = int(row["label_fighter_a_win"])

    a_first = (a_norm, a_id) <= (b_norm, b_id)
    flipped = not a_first

    if not flipped:
        row["model_fighter_a_id"] = a_id
        row["model_fighter_b_id"] = b_id
        row["model_fighter_a_name"] = a_name
        row["model_fighter_b_name"] = b_name
        row["label_model_fighter_a_win"] = canonical_label
    else:
        for left, right in SWAP_KEYS:
            row[left] = canonical_row.get(right)
            row[right] = canonical_row.get(left)
        for key in cols:
            value = canonical_row.get(key)
            if key.endswith("_diff") and isinstance(value, (int, float)):
                row[key] = -float(value)
        row["model_fighter_a_id"] = b_id
        row["model_fighter_b_id"] = a_id
        row["model_fighter_a_name"] = b_name
        row["model_fighter_b_name"] = a_name
        row["label_model_fighter_a_win"] = 1 - canonical_label

    row["was_flipped_from_canonical"] = bool(flipped)
    row["canonical_label_fighter_a_win"] = canonical_label
    return row


def load_dataset(start_date: date, end_date: date | None) -> PreparedDataset:
    cols = feature_columns()
    fighter_a = aliased(Fighter)
    fighter_b = aliased(Fighter)
    selected = [
        BoutTrainingFeature.bout_id,
        BoutTrainingFeature.event_date,
        BoutTrainingFeature.fighter_a_id.label("canonical_fighter_a_id"),
        BoutTrainingFeature.fighter_b_id.label("canonical_fighter_b_id"),
        fighter_a.full_name.label("canonical_fighter_a_name"),
        fighter_b.full_name.label("canonical_fighter_b_name"),
        BoutTrainingFeature.label_fighter_a_win,
        *[getattr(BoutTrainingFeature, name) for name in cols],
    ]
    query = (
        select(*selected)
        .select_from(BoutTrainingFeature)
        .join(Bout, Bout.id == BoutTrainingFeature.bout_id)
        .join(fighter_a, fighter_a.id == BoutTrainingFeature.fighter_a_id)
        .join(fighter_b, fighter_b.id == BoutTrainingFeature.fighter_b_id)
        .where(BoutTrainingFeature.event_date >= start_date)
        .where(BoutTrainingFeature.label_fighter_a_win.is_not(None))
        .where(BoutTrainingFeature.bout_id.is_not(None))
        .where(BoutTrainingFeature.fighter_a_id.is_not(None))
        .where(BoutTrainingFeature.fighter_b_id.is_not(None))
        .where(~func.lower(func.coalesce(Bout.weight_class, "")).like("women%"))
        .order_by(BoutTrainingFeature.event_date.asc(), BoutTrainingFeature.bout_id.asc())
    )
    if end_date is not None:
        query = query.where(BoutTrainingFeature.event_date <= end_date)
    with get_engine().connect() as c:
        rows = [dict(r) for r in c.execute(query).mappings().all()]
    neutral_rows = [_neutralize_row(row, cols=cols) for row in rows]
    return PreparedDataset(rows=neutral_rows, feature_columns=cols)


def split_rows(
    rows: list[dict[str, Any]], test_size: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(rows) < 2:
        raise ValueError("Need at least 2 original neutral bout rows for train/test split.")
    split_idx = int(round(len(rows) * (1.0 - test_size)))
    split_idx = max(1, min(split_idx, len(rows) - 1))
    return rows[:split_idx], rows[split_idx:]


def split_rows_train_cal_test(
    rows: list[dict[str, Any]], train_frac: float, calibration_frac: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if len(rows) < 3:
        raise ValueError("Need at least 3 original neutral bout rows for train/calibration/test.")
    if train_frac <= 0.0 or calibration_frac <= 0.0:
        raise ValueError("train_frac and calibration_frac must be > 0.")
    if train_frac + calibration_frac >= 1.0:
        raise ValueError("train_frac + calibration_frac must be < 1.0.")

    n_rows = len(rows)
    train_end = int(round(n_rows * train_frac))
    cal_end = int(round(n_rows * (train_frac + calibration_frac)))

    train_end = max(1, min(train_end, n_rows - 2))
    cal_end = max(train_end + 1, min(cal_end, n_rows - 1))

    train_rows = rows[:train_end]
    calibration_rows = rows[train_end:cal_end]
    test_rows = rows[cal_end:]
    return train_rows, calibration_rows, test_rows


def mirror_row(row: dict[str, Any]) -> dict[str, Any]:
    mirrored = dict(row)
    mirrored["label_model_fighter_a_win"] = 1 - int(row["label_model_fighter_a_win"])
    mirrored["orientation"] = "neutral_mirrored"
    for left, right in SWAP_KEYS:
        mirrored[left] = row.get(right)
        mirrored[right] = row.get(left)
    for key, value in row.items():
        if key.endswith("_diff") and isinstance(value, (int, float)):
            mirrored[key] = -float(value)
    return mirrored


def build_pairwise_examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        original = dict(row)
        original["orientation"] = "neutral_original"
        out.append(original)
        out.append(mirror_row(row))
    return out


def to_matrix(rows: list[dict[str, Any]], cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x = np.array(
        [
            [
                (1.0 if row[name] else 0.0)
                if isinstance(row[name], bool)
                else (float(row[name]) if row[name] is not None else np.nan)
                for name in cols
            ]
            for row in rows
        ],
        dtype=float,
    )
    y = np.array([int(row["label_model_fighter_a_win"]) for row in rows], dtype=int)
    return x, y


def label_balance(rows: list[dict[str, Any]]) -> dict[str, float]:
    canonical = float(np.mean([int(r["canonical_label_fighter_a_win"]) for r in rows]))
    neutral = float(np.mean([int(r["label_model_fighter_a_win"]) for r in rows]))
    return {
        "canonical_label_positive_rate": canonical,
        "neutral_label_positive_rate": neutral,
    }


def safe_auc(y_true: np.ndarray, prob: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, prob))


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "max": float(np.max(values)),
    }


def binary_metrics(
    y_true: np.ndarray, pred_prob: np.ndarray, pred_label: np.ndarray
) -> dict[str, Any]:
    pos_rate = float(np.mean(y_true))
    matrix = confusion_matrix(y_true, pred_label, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, pred_label)),
        "log_loss": float(log_loss(y_true, pred_prob, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, pred_prob)),
        "roc_auc": safe_auc(y_true, pred_prob),
        "majority_baseline_accuracy": float(max(pos_rate, 1.0 - pos_rate)),
        "positive_class_rate": pos_rate,
        "confusion_matrix": matrix.tolist(),
        "probability_quantiles": quantiles(pred_prob),
    }


def compute_bout_level_metrics(
    test_original_rows: list[dict[str, Any]],
    test_examples: list[dict[str, Any]],
    test_probs: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prob_by_key: dict[tuple[int, str], float] = {}
    for row, prob in zip(test_examples, test_probs, strict=True):
        prob_by_key[(int(row["bout_id"]), str(row["orientation"]))] = float(prob)

    rows: list[dict[str, Any]] = []
    y_true_l: list[int] = []
    y_prob_l: list[float] = []
    canonical_l: list[int] = []
    for row in test_original_rows:
        bid = int(row["bout_id"])
        p_original = prob_by_key[(bid, "neutral_original")]
        p_mirrored = prob_by_key[(bid, "neutral_mirrored")]
        p_adj = (p_original + (1.0 - p_mirrored)) / 2.0
        label = int(row["label_model_fighter_a_win"])
        rows.append(
            {
                "bout_id": bid,
                "event_date": row["event_date"],
                "canonical_fighter_a_id": row["canonical_fighter_a_id"],
                "canonical_fighter_b_id": row["canonical_fighter_b_id"],
                "model_fighter_a_id": row["model_fighter_a_id"],
                "model_fighter_b_id": row["model_fighter_b_id"],
                "model_fighter_a_name": row["model_fighter_a_name"],
                "model_fighter_b_name": row["model_fighter_b_name"],
                "label_model_fighter_a_win": label,
                "p_neutral_original": p_original,
                "p_neutral_mirrored": p_mirrored,
                "p_model_fighter_a_win_symmetry_adjusted": p_adj,
                "predicted_label": int(p_adj >= 0.5),
                "was_flipped_from_canonical": row["was_flipped_from_canonical"],
            }
        )
        y_true_l.append(label)
        y_prob_l.append(p_adj)
        canonical_l.append(int(row["canonical_label_fighter_a_win"]))

    y_true = np.array(y_true_l, dtype=int)
    y_prob = np.array(y_prob_l, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    neutral_pos = float(np.mean(y_true))
    canonical_pos = float(np.mean(np.array(canonical_l, dtype=int)))
    return (
        {
            "bout_level_test_accuracy": float(accuracy_score(y_true, y_pred)),
            "bout_level_test_log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
            "bout_level_test_brier": float(brier_score_loss(y_true, y_prob)),
            "bout_level_test_auc": safe_auc(y_true, y_prob),
            "bout_level_neutral_majority_baseline_accuracy": float(
                max(neutral_pos, 1.0 - neutral_pos)
            ),
            "neutral_label_positive_rate_test": neutral_pos,
            "bout_level_canonical_winner_biased_majority_baseline_accuracy_diagnostic": float(
                max(canonical_pos, 1.0 - canonical_pos)
            ),
        },
        rows,
    )


def date_range(rows: list[dict[str, Any]]) -> tuple[str, str]:
    return str(rows[0]["event_date"]), str(rows[-1]["event_date"])


def write_example_predictions_csv(
    path: Path, rows: list[dict[str, Any]], probs: np.ndarray, preds: np.ndarray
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
        "predicted_probability_model_fighter_a_win",
        "predicted_label",
        "was_flipped_from_canonical",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row, prob, pred in zip(rows, probs, preds, strict=True):
            writer.writerow(
                {
                    "bout_id": row["bout_id"],
                    "event_date": row["event_date"],
                    "model_fighter_a_id": row["model_fighter_a_id"],
                    "model_fighter_b_id": row["model_fighter_b_id"],
                    "model_fighter_a_name": row["model_fighter_a_name"],
                    "model_fighter_b_name": row["model_fighter_b_name"],
                    "orientation": row["orientation"],
                    "label": row["label_model_fighter_a_win"],
                    "predicted_probability_model_fighter_a_win": f"{float(prob):.8f}",
                    "predicted_label": int(pred),
                    "was_flipped_from_canonical": row["was_flipped_from_canonical"],
                }
            )


def write_bout_level_predictions_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "bout_id",
        "event_date",
        "canonical_fighter_a_id",
        "canonical_fighter_b_id",
        "model_fighter_a_id",
        "model_fighter_b_id",
        "model_fighter_a_name",
        "model_fighter_b_name",
        "label_model_fighter_a_win",
        "p_neutral_original",
        "p_neutral_mirrored",
        "p_model_fighter_a_win_symmetry_adjusted",
        "predicted_label",
        "was_flipped_from_canonical",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
